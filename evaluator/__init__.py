from dotenv import load_dotenv
load_dotenv(override=True)

from evaluator.core_evaluator import CoreEvaluator, get_evaluator

__all__ = ["CoreEvaluator", "get_evaluator"]
