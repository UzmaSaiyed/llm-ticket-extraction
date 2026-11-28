import json
from pathlib import Path

import mlflow

RUNS_DIR = Path("results/runs")
EVAL_SETS = {"val": "simple_validation", "stress": "simple_stress_test_messages"}


def main() -> None:
    mlflow.set_tracking_uri("sqlite:///mlflow.db")
    mlflow.set_experiment("ticket-extraction-lora")

    for config_path in sorted(RUNS_DIR.glob("checkpoints/*/run_config.json")):
        name = config_path.parent.name
        if name == "smoke":
            continue
        config = json.loads(config_path.read_text())
        train_loss = config.pop("train_loss")

        with mlflow.start_run(run_name=name):
            mlflow.log_params(config)
            mlflow.log_metric("train_loss", train_loss)
            for label, suffix in EVAL_SETS.items():
                scores = json.loads((RUNS_DIR / f"{name}_{suffix}_scores.json").read_text())
                for metric, value in scores.items():
                    mlflow.log_metric(f"{label}_{metric}", value)
            mlflow.log_artifact(str(config_path))
        print("logged", name)


if __name__ == "__main__":
    main()