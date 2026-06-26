from dotenv import load_dotenv
load_dotenv(override=True)

from datetime import datetime, date
from sqlalchemy import (
    Column, Integer, String, Float, Boolean,
    DateTime, Date, Text, ForeignKey, Index,
)
from sqlalchemy.orm import relationship, DeclarativeBase


class Base(DeclarativeBase):
    pass


class User(Base):
    __tablename__ = "users"

    id = Column(Integer, primary_key=True, autoincrement=True)
    email = Column(String(255), unique=True, nullable=False, index=True)
    username = Column(String(100), unique=True, nullable=False)
    hashed_password = Column(String(255), nullable=False)
    role = Column(String(20), default="user", nullable=False)
    is_active = Column(Boolean, default=True, nullable=False)
    created_at = Column(DateTime, default=datetime.utcnow, nullable=False)
    last_login = Column(DateTime, nullable=True)

    evaluations = relationship("Evaluation", back_populates="user", lazy="select")
    alerts = relationship("Alert", back_populates="user", lazy="select")
    conversations = relationship("ConversationHistory", back_populates="user", lazy="select")

    def __repr__(self) -> str:
        return f"<User id={self.id} email={self.email} role={self.role}>"


class Document(Base):
    __tablename__ = "documents"

    id = Column(Integer, primary_key=True, autoincrement=True)
    name = Column(String(255), unique=True, nullable=False)
    description = Column(Text, nullable=True)
    file_path = Column(String(512), nullable=True)
    raw_text = Column(Text, nullable=True)
    chunk_count = Column(Integer, default=0, nullable=False)
    total_evaluations = Column(Integer, default=0, nullable=False)
    avg_confidence = Column(Float, default=0.0, nullable=False)
    created_at = Column(DateTime, default=datetime.utcnow, nullable=False)
    updated_at = Column(DateTime, default=datetime.utcnow, onupdate=datetime.utcnow, nullable=False)

    evaluations = relationship("Evaluation", back_populates="document", lazy="select")

    def __repr__(self) -> str:
        return f"<Document id={self.id} name={self.name}>"


class Evaluation(Base):
    __tablename__ = "evaluations"

    id = Column(Integer, primary_key=True, autoincrement=True)
    user_id = Column(Integer, ForeignKey("users.id"), nullable=False, index=True)
    document_id = Column(Integer, ForeignKey("documents.id"), nullable=True, index=True)
    question = Column(Text, nullable=False)
    answer = Column(Text, nullable=False)
    context_chunks = Column(Text, nullable=False)        # JSON-encoded list[str]
    ground_truth = Column(Text, nullable=True)
    model_used = Column(String(100), default="gemini-2.5-flash", nullable=False)

    # RAGAS metrics (0.0–1.0)
    faithfulness = Column(Float, nullable=True)
    answer_relevancy = Column(Float, nullable=True)
    context_precision = Column(Float, nullable=True)
    context_recall = Column(Float, nullable=True)

    # LLM-as-Judge scores (1–10)
    accuracy_score = Column(Float, nullable=True)
    completeness_score = Column(Float, nullable=True)
    clarity_score = Column(Float, nullable=True)
    citation_quality_score = Column(Float, nullable=True)
    judge_explanation = Column(Text, nullable=True)

    # Hallucination
    hallucination_rate = Column(Float, nullable=True)   # 0–100 %
    hallucination_details = Column(Text, nullable=True) # JSON

    # Composite score (0–100)
    confidence_score = Column(Float, nullable=True)

    # Cost
    input_tokens = Column(Integer, default=0, nullable=False)
    output_tokens = Column(Integer, default=0, nullable=False)
    cost_usd = Column(Float, default=0.0, nullable=False)

    created_at = Column(DateTime, default=datetime.utcnow, nullable=False, index=True)

    user = relationship("User", back_populates="evaluations")
    document = relationship("Document", back_populates="evaluations")
    alerts = relationship("Alert", back_populates="evaluation", lazy="select")

    __table_args__ = (
        Index("ix_evaluations_user_created", "user_id", "created_at"),
    )

    def __repr__(self) -> str:
        return f"<Evaluation id={self.id} confidence={self.confidence_score}>"


class Alert(Base):
    __tablename__ = "alerts"

    id = Column(Integer, primary_key=True, autoincrement=True)
    evaluation_id = Column(Integer, ForeignKey("evaluations.id"), nullable=True)
    user_id = Column(Integer, ForeignKey("users.id"), nullable=True, index=True)
    alert_type = Column(String(50), nullable=False)     # low_faithfulness | low_confidence | high_hallucination | quota_exceeded | system
    severity = Column(String(20), nullable=False)       # info | warning | critical
    message = Column(Text, nullable=False)
    is_resolved = Column(Boolean, default=False, nullable=False)
    created_at = Column(DateTime, default=datetime.utcnow, nullable=False, index=True)
    resolved_at = Column(DateTime, nullable=True)

    user = relationship("User", back_populates="alerts")
    evaluation = relationship("Evaluation", back_populates="alerts")

    def __repr__(self) -> str:
        return f"<Alert id={self.id} type={self.alert_type} severity={self.severity}>"


class ConversationHistory(Base):
    __tablename__ = "conversation_history"

    id = Column(Integer, primary_key=True, autoincrement=True)
    user_id = Column(Integer, ForeignKey("users.id"), nullable=False, index=True)
    session_id = Column(String(100), nullable=False, index=True)
    role = Column(String(20), nullable=False)            # user | assistant | system
    content = Column(Text, nullable=False)
    evaluation_id = Column(Integer, ForeignKey("evaluations.id"), nullable=True)
    created_at = Column(DateTime, default=datetime.utcnow, nullable=False)

    user = relationship("User", back_populates="conversations")

    def __repr__(self) -> str:
        return f"<ConversationHistory id={self.id} session={self.session_id} role={self.role}>"


class CostTracking(Base):
    __tablename__ = "cost_tracking"

    id = Column(Integer, primary_key=True, autoincrement=True)
    date = Column(Date, nullable=False, index=True)
    model = Column(String(100), nullable=False)
    input_tokens = Column(Integer, default=0, nullable=False)
    output_tokens = Column(Integer, default=0, nullable=False)
    cost_usd = Column(Float, default=0.0, nullable=False)
    document_id = Column(Integer, ForeignKey("documents.id"), nullable=True)
    user_id = Column(Integer, ForeignKey("users.id"), nullable=True)
    created_at = Column(DateTime, default=datetime.utcnow, nullable=False)

    def __repr__(self) -> str:
        return f"<CostTracking id={self.id} date={self.date} cost={self.cost_usd}>"
