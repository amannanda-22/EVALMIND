from dotenv import load_dotenv
load_dotenv(override=True)

import json
import re
from typing import Optional, List, Dict, Any

import structlog

logger = structlog.get_logger()

_llm_judge_instance: Optional["LLMJudge"] = None

_JUDGE_PROMPT_TEMPLATE = """You are an expert LLM output quality judge. Evaluate the following answer strictly based on the provided context.

QUESTION:
{question}

CONTEXT CHUNKS:
{context}

ANSWER TO EVALUATE:
{answer}

Evaluate the answer on these four criteria and return ONLY a valid JSON object — no markdown, no explanation outside the JSON:

{{
  "accuracy": <float 1.0-10.0>,
  "completeness": <float 1.0-10.0>,
  "clarity": <float 1.0-10.0>,
  "citation_quality": <float 1.0-10.0>,
  "explanation": "<combined per-criterion reasoning, one paragraph>"
}}

Scoring guidelines:
- accuracy (1-10): How factually correct is the answer relative to the context?
- completeness (1-10): Does the answer address all parts of the question using available context?
- clarity (1-10): Is the answer clearly written, well-structured, and easy to understand?
- citation_quality (1-10): Does the answer reference specific information from the context rather than being generic?

Return ONLY the JSON object. Do not include ```json fences."""


class LLMJudge:
    """
    Gemini-based LLM judge with exponential backoff retry on quota exhaustion.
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
            logger.info("llm_judge.initialized", model=settings.GEMINI_JUDGE_MODEL)
        except Exception as exc:
            logger.error("llm_judge.init_error", error=str(exc))
            self._model = None

    # ------------------------------------------------------------------
    # JSON extraction helper
    # ------------------------------------------------------------------

    @staticmethod
    def _extract_json(text: str) -> Dict[str, Any]:
        """
        Robustly extract a JSON object from a possibly-wrapped Gemini response.
        """
        # Strip markdown code fences if present
        text = text.strip()
        text = re.sub(r"^```(?:json)?", "", text, flags=re.IGNORECASE).strip()
        text = re.sub(r"```$", "", text).strip()

        # Try direct parse first
        try:
            return json.loads(text)
        except json.JSONDecodeError:
            pass

        # Try to extract first {...} block
        match = re.search(r"\{.*\}", text, re.DOTALL)
        if match:
            try:
                return json.loads(match.group())
            except json.JSONDecodeError:
                pass

        raise ValueError(f"No valid JSON found in response: {text[:200]}")

    # ------------------------------------------------------------------
    # Default error result
    # ------------------------------------------------------------------

    @staticmethod
    def _default_result(explanation: str = "Evaluation failed; default scores assigned.") -> Dict[str, Any]:
        return {
            "accuracy_score": 5.0,
            "completeness_score": 5.0,
            "clarity_score": 5.0,
            "citation_quality_score": 5.0,
            "explanation": explanation,
            "input_tokens": 0,
            "output_tokens": 0,
        }

    # ------------------------------------------------------------------
    # Internal call with tenacity retry
    # ------------------------------------------------------------------

    def _call_gemini_with_retry(self, prompt: str):
        """
        Calls Gemini with up to 3 retries on ResourceExhausted errors,
        with exponential backoff between 2 and 10 seconds.
        Tenacity is imported lazily to avoid import-time overhead.
        """
        try:
            from tenacity import retry, stop_after_attempt, wait_exponential, retry_if_exception_type
            from google.api_core.exceptions import ResourceExhausted

            @retry(
                retry=retry_if_exception_type(ResourceExhausted),
                stop=stop_after_attempt(3),
                wait=wait_exponential(multiplier=1, min=2, max=10),
                reraise=True,
            )
            def _inner():
                return self._model.generate_content(prompt)

            return _inner()

        except ImportError:
            # tenacity not installed — call directly without retry
            return self._model.generate_content(prompt)

    # ------------------------------------------------------------------
    # Public judge method
    # ------------------------------------------------------------------

    async def judge(
        self,
        question: str,
        answer: str,
        context_chunks: List[str],
    ) -> Dict[str, Any]:
        self._ensure_initialized()

        if self._model is None:
            logger.warning("llm_judge.skipped", reason="Model not initialized")
            return self._default_result("Judge model unavailable.")

        context_text = "\n\n".join(
            f"[Chunk {i + 1}]: {chunk}" for i, chunk in enumerate(context_chunks)
        )
        prompt = _JUDGE_PROMPT_TEMPLATE.format(
            question=question,
            context=context_text,
            answer=answer,
        )

        try:
            import asyncio

            loop = asyncio.get_running_loop()
            response = await loop.run_in_executor(None, self._call_gemini_with_retry, prompt)

            response_text = response.text.strip()

            # Extract token counts from usage metadata
            input_tokens: int = 0
            output_tokens: int = 0
            try:
                meta = response.usage_metadata
                input_tokens = meta.prompt_token_count or 0
                output_tokens = meta.candidates_token_count or 0
            except Exception:
                # Estimation fallback
                input_tokens = int(len(prompt.split()) * 1.3)
                output_tokens = int(len(response_text.split()) * 1.3)

            parsed = self._extract_json(response_text)

            def _clamp(val, lo=1.0, hi=10.0) -> float:
                try:
                    return max(lo, min(hi, float(val)))
                except (TypeError, ValueError):
                    return 5.0

            result = {
                "accuracy_score": _clamp(parsed.get("accuracy")),
                "completeness_score": _clamp(parsed.get("completeness")),
                "clarity_score": _clamp(parsed.get("clarity")),
                "citation_quality_score": _clamp(parsed.get("citation_quality")),
                "explanation": str(parsed.get("explanation", "No explanation provided.")),
                "input_tokens": input_tokens,
                "output_tokens": output_tokens,
            }
            logger.info(
                "llm_judge.completed",
                accuracy=result["accuracy_score"],
                completeness=result["completeness_score"],
            )
            return result

        except Exception as exc:
            logger.error("llm_judge.judge_error", error=str(exc))
            return self._default_result(f"Judge error: {exc}")


# ------------------------------------------------------------------
# Module-level singleton
# ------------------------------------------------------------------

def get_llm_judge() -> LLMJudge:
    global _llm_judge_instance
    if _llm_judge_instance is None:
        _llm_judge_instance = LLMJudge()
    return _llm_judge_instance
