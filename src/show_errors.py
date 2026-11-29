import argparse
import json


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("predictions", help="path to a *_predictions.jsonl file")
    args = parser.parse_args()

    wrong = 0
    with open(args.predictions, encoding="utf-8") as handle:
        for line in handle:
            row = json.loads(line)
            try:
                predicted = json.loads(row["prediction"])
            except json.JSONDecodeError:
                predicted = {}
            same = (
                predicted.get("category") == row["category"]
                and predicted.get("intent") == row["intent"]
            )
            if same:
                continue
            wrong += 1
            print(f"text:      {row['text']}")
            print(f"expected:  {row['category']} / {row['intent']}")
            print(f"predicted: {predicted.get('category')} / {predicted.get('intent')}")
            print()
    print(f"{wrong} wrong")


if __name__ == "__main__":
    main()