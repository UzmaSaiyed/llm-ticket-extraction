# Support Message Extraction with a LoRA Fine-Tuned Qwen2.5-1.5B

Fine-tunes a small open-source language model to read a customer-support message and return its category and intent as JSON. The fine-tuned model is compared with the original model on the same test set, and served through a FastAPI service in Docker.

```
Input:  "I want my money back for order 123"
Output: {"status": "ok", "category": "REFUND", "intent": "get_refund"}
```

## Results

Test set: 486 messages that were never used for any decision. The stress set is 54 messages in a different writing style, not used to choose settings.

| Model | Test exact match | Intent | Category | Field F1 | Valid-intent rate |
|---|---|---|---|---|---|
| Original, simple prompt | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |
| Original, engineered prompt | 0.512 | 0.658 | 0.720 | 0.689 | 0.916 |
| Fine-tuned (rank 4, 2,997 examples) | 0.992 | 0.992 | 0.998 | 0.995 | 0.998 |

Stress set (exact match): original with engineered prompt 0.519, fine-tuned 0.944.

Metric meanings: exact match needs both category and intent correct. Field F1 scores each field separately. Valid-intent rate is the share of outputs whose intent is one of the 27 allowed labels.

## Data

- Source: the Bitext customer-support dataset from Hugging Face (27 intents, grouped into 11 categories in `src/schema.py`).
- Cleaning: lowercased and normalised text, removed duplicates and messages with conflicting labels (26,872 to 23,984 messages).
- Split: stratified by intent, seed 42. Training uses 2,997 messages (111 per intent), validation 486 and test 486 (18 per intent each).
- A TF-IDF similarity check (`src/leakage_check.py`) compares validation messages with training messages to find near-duplicates.

## Experiments

Six LoRA runs on a Colab T4, tracked in MLflow. Full table and the rule for picking the final model: [results/experiments.md](results/experiments.md).

| Run | Training examples | Adapter | Validation exact | Stress exact |
|---|---|---|---|---|
| n108_rank16 | 108 | rank 16 | 0.362 | 0.389 |
| n297_rank16 | 297 | rank 16 | 0.924 | 0.889 |
| n999_rank16 | 999 | rank 16 | 0.992 | 0.870 |
| rank16_lr2e-4_ep2 | 2,997 | rank 16 | 0.996 | 0.926 |
| n2997_rank16_ep1 | 2,997 | rank 16, 1 epoch | 0.994 | 0.926 |
| n2997_rank4 | 2,997 | rank 4 | 0.994 | 0.944 |

The final model was chosen on validation scores only: highest score, and the smaller adapter when runs were within 2 messages of each other.

![MLflow runs](docs/mlflow_runs.png)

## Limits

- The dataset is synthetic. The 0.992 test score is on messages written in the same style as the training data, so it is higher than real-world performance would be.
- The 54 stress messages were drafted with AI help and reviewed by me. It is a small set, so one message changes the score by about 0.02. A few labels in it are debatable (for example, invoice-related messages).
- The model can still return a label outside the 27 (valid-intent rate 0.998 on test, 0.981 on the stress set). The API therefore checks every output and returns `status: "unknown"` when the intent is not in the schema or does not match its category.
- Not tested on real customer messages, other languages, or messages with several requests.

## Run the service

The adapter is hosted on Hugging Face: [UzmaSaiyed/ticket-extraction-lora](https://huggingface.co/UzmaSaiyed/ticket-extraction-lora). The first start downloads the base model, which takes a few minutes.

With Docker:

```
docker build -t ticket-extraction .
docker run --rm -p 8000:8000 -v hf_cache:/root/.cache/huggingface ticket-extraction
```

Without Docker (Python 3.11):

```
pip install -r requirements-serve.txt
uvicorn src.service:app --port 8000
```

Test it (PowerShell):

```
Invoke-RestMethod -Method Post -Uri http://localhost:8000/extract -ContentType "application/json" -Body '{"text":"I want my money back for order 123"}'
```

Endpoints: `GET /health` and `POST /extract` (text of 1 to 1000 characters). CPU inference works but is slow; a GPU is used automatically when available.

## Reproduce

```
pip install -r requirements.txt
python -m src.prepare_data
python -m pytest
python -m src.evaluate --split validation --prompt engineered
```

Training was run on a Colab T4 with `python -m src.train --run-name n2997_rank4 --rank 4`. The test set is only used with the `--final` flag in `src.evaluate`.

## Project structure

```
src/schema.py          intents and categories
src/prepare_data.py    cleaning and splitting
src/prompts.py         simple and engineered prompts
src/metrics.py         exact match, field F1, JSON validity
src/evaluate.py        scores a model or adapter on a split
src/train.py           LoRA training
src/leakage_check.py   near-duplicate check
src/log_to_mlflow.py   logs saved runs to MLflow
src/validation.py      checks model output against the schema
src/extractor.py       loads the model and adapter
src/service.py         FastAPI app
src/publish_adapter.py uploads the adapter to Hugging Face
eval_sets/             54-message stress set
results/               baselines, experiments, final scores
tests/                 unit tests
```