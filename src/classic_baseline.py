import argparse
import json
import time
from pathlib import Path

import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline

from src.metrics import score
from src.schema import INTENT_TO_CATEGORY

SETS = {
    "validation": "data/validation.jsonl",
    "stress": "eval_sets/stress_test_messages.jsonl",
}
TEST_FILE = "data/test.jsonl"


def load(path: str) -> pd.DataFrame:
    return pd.read_json(path, lines=True)


def as_model_output(intents) -> list[str]:
    return [
        json.dumps({"category": INTENT_TO_CATEGORY[intent], "intent": intent})
        for intent in intents
    ]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--final", action="store_true", help="also score the test set")
    parser.add_argument("--out", default="results")
    args = parser.parse_args()

    train = load("data/train.jsonl")
    model = make_pipeline(
        TfidfVectorizer(ngram_range=(1, 2), lowercase=True),
        LogisticRegression(max_iter=1000),
    )
    start = time.time()
    model.fit(train["text"], train["intent"])
    print(f"trained in {time.time() - start:.1f} seconds on {len(train)} messages")

    sets = dict(SETS)
    if args.final:
        sets["test"] = TEST_FILE

    out_dir = Path(args.out)
    out_dir.mkdir(exist_ok=True)
    for name, path in sets.items():
        df = load(path)
        predictions = as_model_output(model.predict(df["text"]))
        results = score(predictions, df[["category", "intent"]].to_dict("records"))
        (out_dir / f"classic_baseline_{name}_scores.json").write_text(
            json.dumps(results, indent=2)
        )
        print(name, {key: round(value, 3) for key, value in results.items()})


if __name__ == "__main__":
    main()