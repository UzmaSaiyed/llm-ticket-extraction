# Support Message Extraction with a LoRA Fine-Tuned Qwen2.5-1.5B

Fine-tunes a small open-source language model to read a customer-support message and return its category and intent as JSON. The fine-tuned model is compared with the original model and with a classic TF-IDF classifier on the same test set, and served through a FastAPI service in Docker.

```
Input:  "I want my money back for order 123"
Output: {"status": "ok", "category": "REFUND", "intent": "get_refund"}
```

## Results

Test set: 486 messages that were never used for any decision. The stress set is 54 messages in a different writing style, not used to choose settings.

Metric meanings: exact match needs both category and intent correct. Field F1 scores each field separately. Valid-intent rate is the share of outputs whose intent is one of the 27 allowed labels.

| Model | Test exact match | Intent | Category | Field F1 | Valid-intent rate |
|---|---|---|---|---|---|
| Original, simple prompt | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |
| Original, engineered prompt | 0.512 | 0.658 | 0.720 | 0.689 | 0.916 |
| TF-IDF + logistic regression (no LLM) | 0.971 | 0.971 | 0.994 | 0.983 | 1.000 |
| Fine-tuned (rank 4, 2,997 examples) | 0.992 | 0.992 | 0.998 | 0.995 | 0.998 |

Stress set (exact match): original with engineered prompt 0.519; TF-IDF + logistic regression 0.704; fine-tuned 0.944.

### Comparison with a classic baseline

A TF-IDF + logistic regression classifier (default settings, no tuning, trains in about a second on a laptop CPU) was scored with the same metrics.

- On messages in the training style, it is close to the fine-tuned model: 0.971 against 0.992 exact match on the test set.
- On the 54 different-style messages, it drops to 0.704 (38 correct), while the fine-tuned model gets 0.944 (51 correct).

For this dataset alone, the simple classifier is already strong. The fine-tuned model's advantage is mainly robustness to different wording. The classifier was not tuned and the stress set is small, so treat the size of the gap as indicative.

Its valid-intent rate is always 1.0, because it can only choose from the 27 labels. The LLM generates text, so it needs the output check in the API.

## Data

- Source: the Bitext customer-support dataset from Hugging Face (27 intents, grouped into 11 categories in `src/schema.py`). See the dataset card for its licence.
- Cleaning: duplicates and conflicting labels were found by comparing lowercased text with punctuation removed. The messages themselves are kept as written (whitespace trimmed). 26,872 messages became 23,984.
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

## Error analysis

The fine-tuned model got 3 of the 54 stress messages wrong.

- "Where can I see the bills for my past orders in my account?" Expected `check_invoice`, predicted `check_order_history`, which is not one of the 27 labels (this is the one invalid intent behind the 0.981). The expected label is also debatable, since the message mixes bills and past orders.
- "If I cancel my order after it has been packed, will I be charged anything? What is the cancellation fee?" Expected `check_cancellation_fee`, predicted `cancel_order`. A real error: the message asks about a fee, but the model reacted to "cancel my order".
- "How much do you charge to cancel a purchase? I need to know before I decide." The same mistake. The model also returned category `CANCEL` with intent `cancel_order`, a pair that does not exist in the schema, so the API would return `status: "unknown"` for it.

The API would return `status: "unknown"` for two of the three. The second message gets a valid-looking but wrong answer (`ORDER / cancel_order`), which no output check can catch.

The model confuses cancelling an order with asking about the cancellation fee. More training examples of fee questions could help, but that was not done, so the stress set stays a clean, unseen test.


## Limits

- The dataset is synthetic. The 0.992 test score is on messages written in the same style as the training data, so it is higher than real-world performance would be.
- The category is determined by the intent (a fixed lookup in `src/schema.py`), so the task is effectively 27-way intent classification returned as JSON.
- The 54 stress messages were drafted with AI help and reviewed by me. It is a small set, so one message changes the score by about 0.02. A few labels in it are debatable (for example, invoice-related messages).
- Each run used one seed, so differences of one or two messages between runs are not meaningful.
- The model can still return a label outside the 27 (valid-intent rate 0.998 on test, 0.981 on the stress set). The API therefore checks every output and returns `status: "unknown"` when the intent is not in the schema or does not match its category.
- Not tested on real customer messages, other languages, or messages with several requests.

## Run the service

The adapter is hosted on Hugging Face: [UzmaSaiyed/ticket-extraction-lora](https://huggingface.co/UzmaSaiyed/ticket-extraction-lora). The first start downloads the base model, which takes a few minutes.

With Docker:

```
docker build -t ticket-extraction .
docker run --rm -p 8000:8000 -v hf_cache:/root/.cache/huggingface ticket-extraction
```

Without Docker (Python 3.11, as in the Docker image):

```
pip install -r requirements-serve.txt
uvicorn src.service:app --port 8000
```

Test it (PowerShell):

```
Invoke-RestMethod -Method Post -Uri http://localhost:8000/extract -ContentType "application/json" -Body '{"text":"I want my money back for order 123"}'
```

Endpoints: `GET /health` and `POST /extract` (text of 1 to 1000 characters). CPU inference works but is slow; a GPU is used automatically when available.

Latency on a laptop CPU, in Docker, with 20 short messages after one warm-up request: median 4.75 s, slowest 5.21 s per request (`python -m src.measure_latency`). That is too slow for real traffic on CPU, so a GPU or a smaller model would be needed for production use.

## Reproduce

```
pip install -r requirements.txt
python -m src.prepare_data
python -m pytest
python -m src.classic_baseline
```

The LLM steps need a GPU and `pip install -r requirements-serve.txt`. Training and the LLM evaluation were run on a Colab T4: `python -m src.train --run-name n2997_rank4 --rank 4`, then `python -m src.evaluate --split validation --prompt engineered`. The test set is only used with the `--final` flag in `src.evaluate` and in `src.classic_baseline`.

## Project structure

```
src/schema.py             intents and categories
src/prepare_data.py       cleaning and splitting
src/prompts.py            simple and engineered prompts
src/metrics.py            exact match, field F1, JSON validity
src/evaluate.py           scores a model or adapter on a split
src/classic_baseline.py   TF-IDF + logistic regression baseline
src/train.py              LoRA training
src/leakage_check.py      near-duplicate check
src/log_to_mlflow.py      logs saved runs to MLflow
src/validation.py         checks model output against the schema
src/extractor.py          loads the model and adapter
src/service.py            FastAPI app
src/measure_latency.py    times requests to the running service
src/publish_adapter.py    uploads the adapter to Hugging Face
eval_sets/                54-message stress set
results/                  baselines, experiments, final scores
tests/                    unit tests

```