from src.metrics import parse_prediction
from src.schema import INTENT_TO_CATEGORY

UNKNOWN = {"status": "unknown", "category": None, "intent": None}


def check_prediction(raw: str) -> dict:
    prediction = parse_prediction(raw)
    if prediction:
        intent = prediction.get("intent")
        category = prediction.get("category")
        if (
            isinstance(intent, str)
            and isinstance(category, str)
            and INTENT_TO_CATEGORY.get(intent) == category
        ):
            return {"status": "ok", "category": category, "intent": intent}
    return dict(UNKNOWN)