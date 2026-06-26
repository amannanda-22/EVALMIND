"""
Documents routes — list, upload, delete documents and their evaluations.
"""
from dotenv import load_dotenv
load_dotenv(override=True)

import io
import os
import re
from datetime import datetime
from typing import Any, Dict, List, Optional

import structlog
from fastapi import APIRouter, Depends, File, Form, HTTPException, Query, UploadFile, status
from pydantic import BaseModel, ConfigDict
from sqlalchemy.orm import Session

from api.auth.utils import get_current_active_user
from database.connection import get_db
from database.models import Document, Evaluation, User

logger = structlog.get_logger()

router = APIRouter(prefix="/documents", tags=["Documents"])


# ─── Schemas ───────────────────────────────────────────────────────────────────

class DocumentOut(BaseModel):
    id: int
    name: str
    description: Optional[str] = None
    file_path: Optional[str] = None
    chunk_count: int = 0
    total_evaluations: int
    avg_confidence: float
    created_at: datetime
    updated_at: datetime

    model_config = ConfigDict(from_attributes=True)


class EvalItem(BaseModel):
    id: int
    question: str
    answer: str
    confidence_score: Optional[float] = None
    faithfulness: Optional[float] = None
    hallucination_rate: Optional[float] = None
    model_used: str
    created_at: datetime

    model_config = ConfigDict(from_attributes=True)


# ─── PDF helpers ───────────────────────────────────────────────────────────────

def _parse_pdf(content: bytes) -> tuple:
    """Return (raw_text, chunks, chunk_count).  Falls back gracefully if pypdf missing."""
    try:
        from pypdf import PdfReader
        reader = PdfReader(io.BytesIO(content))
        pages = []
        for page in reader.pages:
            try:
                text = page.extract_text() or ""
                if text.strip():
                    pages.append(text.strip())
            except Exception:
                pass
        raw_text = "\n\n".join(pages)
        chunks = _create_chunks(raw_text)
        return raw_text, chunks, len(chunks)
    except ImportError:
        logger.warning("pypdf_not_installed", note="Install pypdf to enable PDF text extraction")
        return "", [], 0
    except Exception as exc:
        logger.error("pdf_parse_error", error=str(exc))
        return "", [], 0


def _create_chunks(text: str, max_words: int = 500) -> List[str]:
    """Split text into chunks of approximately max_words words."""
    if not text or not text.strip():
        return []
    paragraphs = [p.strip() for p in re.split(r"\n{2,}", text) if p.strip()]
    chunks: List[str] = []
    current: List[str] = []
    current_words = 0

    for para in paragraphs:
        words = para.split()
        if current_words + len(words) > max_words and current:
            chunks.append("\n\n".join(current))
            current = [para]
            current_words = len(words)
        else:
            current.append(para)
            current_words += len(words)

    if current:
        chunks.append("\n\n".join(current))

    return chunks if chunks else [text[:3000]]


# ─── Routes ────────────────────────────────────────────────────────────────────

@router.get("/", response_model=List[DocumentOut])
def list_documents(
    page: int = Query(1, ge=1),
    per_page: int = Query(50, ge=1, le=100),
    current_user: User = Depends(get_current_active_user),
    db: Session = Depends(get_db),
) -> List[DocumentOut]:
    """Return all documents visible to the current user."""
    offset = (page - 1) * per_page

    # All authenticated users see all documents — documents are a shared knowledge base.
    # Restricting by prior evaluations caused newly-uploaded PDFs to be invisible.
    rows = (
        db.query(Document)
        .order_by(Document.created_at.desc())
        .offset(offset)
        .limit(per_page)
        .all()
    )

    return [DocumentOut.model_validate(d) for d in rows]


@router.post("/upload", response_model=DocumentOut, status_code=status.HTTP_201_CREATED)
async def upload_document(
    file: UploadFile = File(...),
    description: Optional[str] = Form(default=None),
    current_user: User = Depends(get_current_active_user),
    db: Session = Depends(get_db),
) -> DocumentOut:
    """Upload a PDF, parse it, store chunks, and create a Document record."""
    # Validate
    fname = file.filename or "upload.pdf"
    if not fname.lower().endswith(".pdf") and file.content_type not in ("application/pdf", "application/octet-stream"):
        raise HTTPException(status_code=400, detail="Only PDF files are supported")

    content = await file.read()
    if not content:
        raise HTTPException(status_code=400, detail="Uploaded file is empty")

    # Duplicate check
    existing = db.query(Document).filter(Document.name == fname).first()
    if existing:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail=f"A document named '{fname}' already exists. Delete it first or rename the file.",
        )

    # Save file to disk
    from config.settings import get_settings
    settings = get_settings()
    docs_dir = settings.DATA_DIR / "documents"
    docs_dir.mkdir(parents=True, exist_ok=True)

    safe_name = re.sub(r"[^\w\-_\. ]", "_", fname).strip().replace(" ", "_")
    file_path = docs_dir / safe_name
    with open(file_path, "wb") as fh:
        fh.write(content)

    # Parse PDF
    raw_text, _chunks, chunk_count = _parse_pdf(content)

    # Create DB record
    doc = Document(
        name=fname,
        description=description or f"Uploaded PDF — {len(content) // 1024} KB, {chunk_count} chunks",
        file_path=str(file_path),
        raw_text=raw_text[:60000] if raw_text else None,  # store up to 60K chars
        chunk_count=chunk_count,
        total_evaluations=0,
        avg_confidence=0.0,
    )
    db.add(doc)
    db.commit()
    db.refresh(doc)

    logger.info(
        "document_uploaded",
        document_id=doc.id,
        name=fname,
        size_kb=len(content) // 1024,
        chunks=chunk_count,
        user_id=current_user.id,
    )

    return DocumentOut.model_validate(doc)


@router.get("/{document_id}/chunks")
def get_document_chunks(
    document_id: int,
    max_chunks: int = Query(20, ge=1, le=100),
    current_user: User = Depends(get_current_active_user),
    db: Session = Depends(get_db),
) -> Dict[str, Any]:
    """Return parsed text chunks from an uploaded document."""
    doc = db.query(Document).filter(Document.id == document_id).first()
    if not doc:
        raise HTTPException(status_code=404, detail="Document not found")

    if not doc.raw_text:
        return {
            "document_id": document_id,
            "name": doc.name,
            "chunks": [],
            "total_chunks": 0,
            "note": "No text content available — document may not have been uploaded as a PDF.",
        }

    chunks = _create_chunks(doc.raw_text)
    return {
        "document_id": document_id,
        "name": doc.name,
        "chunks": chunks[:max_chunks],
        "total_chunks": len(chunks),
    }


@router.get("/{document_id}/evaluations")
def get_document_evaluations(
    document_id: int,
    limit: int = Query(20, ge=1, le=100),
    offset: int = Query(0, ge=0),
    current_user: User = Depends(get_current_active_user),
    db: Session = Depends(get_db),
) -> Dict[str, Any]:
    """Return evaluations belonging to a specific document."""
    doc = db.query(Document).filter(Document.id == document_id).first()
    if not doc:
        raise HTTPException(status_code=404, detail="Document not found")

    q = db.query(Evaluation).filter(Evaluation.document_id == document_id)
    if current_user.role != "admin":
        q = q.filter(Evaluation.user_id == current_user.id)

    total = q.count()
    rows = q.order_by(Evaluation.created_at.desc()).offset(offset).limit(limit).all()

    items = [
        {
            "id": r.id,
            "question": r.question,
            "answer": (r.answer or "")[:300],
            "confidence_score": r.confidence_score,
            "faithfulness": r.faithfulness,
            "hallucination_rate": r.hallucination_rate,
            "model_used": r.model_used,
            "created_at": r.created_at.isoformat() if r.created_at else None,
        }
        for r in rows
    ]

    return {"total": total, "items": items}


@router.delete("/{document_id}", status_code=status.HTTP_200_OK)
def delete_document(
    document_id: int,
    current_user: User = Depends(get_current_active_user),
    db: Session = Depends(get_db),
) -> dict:
    """Delete a document and its associated file. Admins can delete any; users can delete own."""
    doc = db.query(Document).filter(Document.id == document_id).first()
    if not doc:
        raise HTTPException(status_code=404, detail="Document not found")

    if current_user.role != "admin":
        # Check user has at least one evaluation for this doc
        has_eval = (
            db.query(Evaluation)
            .filter(Evaluation.document_id == document_id, Evaluation.user_id == current_user.id)
            .first()
        )
        if not has_eval:
            raise HTTPException(status_code=403, detail="Access denied")

    doc_name = doc.name
    file_path = doc.file_path

    db.delete(doc)
    db.commit()

    # Remove file from disk (best-effort)
    if file_path:
        try:
            if os.path.exists(file_path):
                os.remove(file_path)
        except Exception as exc:
            logger.warning("document_file_delete_failed", path=file_path, error=str(exc))

    logger.info("document_deleted", document_id=document_id, name=doc_name, user_id=current_user.id)
    return {"detail": f"Document '{doc_name}' deleted successfully"}
