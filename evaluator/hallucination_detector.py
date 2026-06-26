from dotenv import load_dotenv
load_dotenv(override=True)

import json
import re
from typing import Optional, List, Dict, Any, Set

import structlog

logger = structlog.get_logger()

_detector_instance: Optional["HallucinationDetector"] = None

_STOPWORDS: Set[str] = {
    'the', 'and', 'or', 'but', 'is', 'are', 'was', 'were', 'be', 'been',
    'has', 'have', 'had', 'do', 'does', 'did', 'will', 'would', 'should',
    'could', 'may', 'might', 'must', 'shall', 'this', 'that', 'these',
    'those', 'with', 'for', 'from', 'into', 'about', 'also', 'which',
    'who', 'what', 'when', 'where', 'how', 'why', 'its', 'their', 'our',
    'your', 'his', 'her', 'we', 'they', 'it', 'he', 'she', 'you', 'all',
    'can', 'more', 'than', 'not', 'any', 'some', 'one', 'two', 'three',
    'very', 'just', 'use', 'used', 'using', 'both', 'each', 'such',
    'then', 'since', 'there', 'after', 'before', 'during', 'while',
}

_CLAIM_EXTRACTION_PROMPT = """You are an expert fact-checker. Extract all distinct factual claims from the following answer.

ANSWER:
{answer}

Return ONLY a JSON array of strings — one string per factual claim. Example:
["The capital of France is Paris.", "Water boils at 100 degrees Celsius."]

Do not include opinions, hedges, or non-factual statements. Return ONLY the JSON array with no markdown fences."""

_CLAIM_VERIFICATION_PROMPT = """You are a fact-checking assistant. Given a set of context chunks and a list of factual claims, determine whether each claim is supported, unsupported, or uncertain based solely on the provided context.

CONTEXT:
{context}

CLAIMS TO VERIFY:
{claims_json}

For each claim return a JSON array where each element has:
{{
  "claim": "<original claim text>",
  "verdict": "SUPPORTED" | "UNSUPPORTED" | "UNCERTAIN",
  "evidence": "<brief quote or explanation from the context that led to this verdict>"
}}

Return ONLY the JSON array. No markdown fences. No extra text."""


class HallucinationDetector:
    """
    Two-step Gemini-based hallucination detector with rule-based fallback.
    Step 1: Extract factual claims from the answer.
    Step 2: Verify each claim against the provided context chunks.
    Falls back to keyword-overlap heuristic when LLM is unavailable.
    Lazy-initialized; never connects at import time.
    """

    def __init__(self) -> None:
        self._model = None
        self._initialized: bool = False

    def _ensure_initialized(self) -> None:
        if self._initialized:
            return
        self._initialized = True
        try:
            import google.generativeai as genai
            from config.settings import get_settings

            settings = get_settings()
            genai.configure(api_key=settings.GOOGLE_API_KEY)
            self._model = genai.GenerativeModel(settings.GEMINI_JUDGE_MODEL)
            logger.info("hallucination_detector.initialized")
        except Exception as exc:
            logger.error("hallucination_detector.init_error", error=str(exc))
            self._model = None

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _extract_json_array(text: str) -> list:
        text = text.strip()
        text = re.sub(r"^```(?:json)?", "", text, flags=re.IGNORECASE).strip()
        text = re.sub(r"```$", "", text).strip()
        try:
            parsed = json.loads(text)
            if isinstance(parsed, list):
                return parsed
        except json.JSONDecodeError:
            pass
        match = re.search(r"\[.*\]", text, re.DOTALL)
        if match:
            try:
                parsed = json.loads(match.group())
                if isinstance(parsed, list):
                    return parsed
            except json.JSONDecodeError:
                pass
        return []

    @staticmethod
    def _empty_result() -> Dict[str, Any]:
        return {
            "claims": [],
            "hallucination_rate": 0.0,
            "supported_count": 0,
            "unsupported_count": 0,
            "uncertain_count": 0,
            "total_claims": 0,
            "details_json": json.dumps([]),
        }

    def _call_model(self, prompt: str) -> str:
        """Synchronous Gemini call returning response text."""
        response = self._model.generate_content(prompt)
        return response.text.strip()

    # ------------------------------------------------------------------
    # Rule-based fallback — no LLM required
    # ------------------------------------------------------------------

    def _rule_based_detect(
        self,
        answer: str,
        context_chunks: List[str],
    ) -> Dict[str, Any]:
        """
        Keyword-overlap hallucination detection used when the LLM is unavailable.
        Splits the answer into sentences, computes word overlap with context,
        and marks sentences as SUPPORTED / UNCERTAIN / UNSUPPORTED based on overlap ratio.
        """
        context_text = " ".join(context_chunks).lower()
        context_words: Set[str] = set(re.findall(r'\b[a-z]{3,}\b', context_text)) - _STOPWORDS

        # Split answer into sentences
        raw_sentences = re.split(r'(?<=[.!?])\s+', answer.strip())
        sentences = [s.strip() for s in raw_sentences if len(s.strip()) > 15]

        if not sentences:
            return self._empty_result()

        verified_claims: List[Dict[str, Any]] = []
        for sentence in sentences[:12]:
            sent_words: Set[str] = set(re.findall(r'\b[a-z]{3,}\b', sentence.lower())) - _STOPWORDS
            if not sent_words:
                continue

            overlap = len(sent_words & context_words) / len(sent_words)

            if overlap >= 0.35:
                verdict = "SUPPORTED"
                evidence = f"~{overlap:.0%} of key terms found in context"
            elif overlap >= 0.12:
                verdict = "UNCERTAIN"
                evidence = f"Only ~{overlap:.0%} of key terms match context"
            else:
                verdict = "UNSUPPORTED"
                evidence = f"Very low overlap (~{overlap:.0%}) — not grounded in context"

            verified_claims.append({
                "claim": sentence,
                "verdict": verdict,
                "evidence": evidence,
            })

        if not verified_claims:
            return self._empty_result()

        supported_count = sum(1 for c in verified_claims if c["verdict"] == "SUPPORTED")
        unsupported_count = sum(1 for c in verified_claims if c["verdict"] == "UNSUPPORTED")
        uncertain_count = sum(1 for c in verified_claims if c["verdict"] == "UNCERTAIN")
        total_claims = len(verified_claims)

        hallucination_rate = round((unsupported_count / total_claims) * 100, 2)

        logger.info(
            "hallucination_detector.rule_based_complete",
            total=total_claims,
            unsupported=unsupported_count,
            rate=hallucination_rate,
        )

        return {
            "claims": verified_claims,
            "hallucination_rate": hallucination_rate,
            "supported_count": supported_count,
            "unsupported_count": unsupported_count,
            "uncertain_count": uncertain_count,
            "total_claims": total_claims,
            "details_json": json.dumps(verified_claims, ensure_ascii=False),
        }

    # ------------------------------------------------------------------
    # Public detect method
    # ------------------------------------------------------------------

    async def detect(
        self,
        answer: str,
        context_chunks: List[str],
    ) -> Dict[str, Any]:
        self._ensure_initialized()

        if not answer or not answer.strip():
            return self._empty_result()

        # LLM not available — use rule-based fallback immediately
        if self._model is None:
            logger.info("hallucination_detector.using_rule_based_fallback", reason="model_not_initialized")
            return self._rule_based_detect(answer, context_chunks)

        import asyncio
        loop = asyncio.get_running_loop()

        context_text = "\n\n".join(
            f"[Chunk {i + 1}]: {chunk}" for i, chunk in enumerate(context_chunks)
        )

        # ------------------------------------------------------------------
        # Step 1: Extract factual claims
        # ------------------------------------------------------------------
        claims: List[str] = []
        try:
            extraction_prompt = _CLAIM_EXTRACTION_PROMPT.format(answer=answer)
            raw_claims_text = await loop.run_in_executor(
                None, self._call_model, extraction_prompt
            )
            parsed_claims = self._extract_json_array(raw_claims_text)
            claims = [str(c).strip() for c in parsed_claims if c and str(c).strip()]
            logger.info("hallucination_detector.claims_extracted", count=len(claims))
        except Exception as exc:
            logger.warning("hallucination_detector.extraction_error", error=str(exc))
            # Fall back to rule-based on any LLM error
            return self._rule_based_detect(answer, context_chunks)

        if not claims:
            logger.info("hallucination_detector.no_claims_found")
            return self._rule_based_detect(answer, context_chunks)

        # ------------------------------------------------------------------
        # Step 2: Verify all claims against context in a single batch call
        # ------------------------------------------------------------------
        verified_claims: List[Dict[str, Any]] = []
        try:
            claims_json_str = json.dumps(claims, ensure_ascii=False)
            verification_prompt = _CLAIM_VERIFICATION_PROMPT.format(
                context=context_text,
                claims_json=claims_json_str,
            )
            raw_verification_text = await loop.run_in_executor(
                None, self._call_model, verification_prompt
            )
            parsed_verifications = self._extract_json_array(raw_verification_text)

            valid_verdicts = {"SUPPORTED", "UNSUPPORTED", "UNCERTAIN"}
            for item in parsed_verifications:
                if not isinstance(item, dict):
                    continue
                verdict = str(item.get("verdict", "UNCERTAIN")).upper()
                if verdict not in valid_verdicts:
                    verdict = "UNCERTAIN"
                verified_claims.append(
                    {
                        "claim": str(item.get("claim", "")),
                        "verdict": verdict,
                        "evidence": str(item.get("evidence", "")),
                    }
                )

            logger.info(
                "hallucination_detector.verification_complete",
                total=len(verified_claims),
            )
        except Exception as exc:
            logger.warning("hallucination_detector.verification_error", error=str(exc))
            # Fall back to rule-based if LLM verification fails
            return self._rule_based_detect(answer, context_chunks)

        # If LLM returned no parseable verifications, fall back
        if not verified_claims:
            return self._rule_based_detect(answer, context_chunks)

        # ------------------------------------------------------------------
        # Compute statistics
        # ------------------------------------------------------------------
        supported_count = sum(1 for vc in verified_claims if vc["verdict"] == "SUPPORTED")
        unsupported_count = sum(1 for vc in verified_claims if vc["verdict"] == "UNSUPPORTED")
        uncertain_count = sum(1 for vc in verified_claims if vc["verdict"] == "UNCERTAIN")
        total_claims = len(verified_claims)

        hallucination_rate = 0.0
        if total_claims > 0:
            hallucination_rate = round((unsupported_count / total_claims) * 100, 2)

        return {
            "claims": verified_claims,
            "hallucination_rate": hallucination_rate,
            "supported_count": supported_count,
            "unsupported_count": unsupported_count,
            "uncertain_count": uncertain_count,
            "total_claims": total_claims,
            "details_json": json.dumps(verified_claims, ensure_ascii=False),
        }


# ------------------------------------------------------------------
# Module-level singleton
# ------------------------------------------------------------------

def get_hallucination_detector() -> HallucinationDetector:
    global _detector_instance
    if _detector_instance is None:
        _detector_instance = HallucinationDetector()
    return _detector_instance
