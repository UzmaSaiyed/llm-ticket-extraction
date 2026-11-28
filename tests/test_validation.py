from src.validation import check_prediction


def test_valid_prediction_is_returned():
    result = check_prediction('{"category": "ORDER", "intent": "cancel_order"}')
    assert result == {"status": "ok", "category": "ORDER", "intent": "cancel_order"}


def test_made_up_intent_becomes_unknown():
    result = check_prediction('{"category": "ORDER", "intent": "order_history"}')
    assert result["status"] == "unknown"
    assert result["intent"] is None


def test_category_that_does_not_match_the_intent_becomes_unknown():
    result = check_prediction('{"category": "REFUND", "intent": "cancel_order"}')
    assert result["status"] == "unknown"


def test_invalid_json_becomes_unknown():
    assert check_prediction("not json")["status"] == "unknown"


def test_non_text_values_do_not_crash():
    result = check_prediction('{"category": ["ORDER"], "intent": ["cancel_order"]}')
    assert result["status"] == "unknown"