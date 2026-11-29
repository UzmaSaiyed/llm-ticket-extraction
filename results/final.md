# Final results

Test set: 486 messages, never used for any decision. Stress set: 54 messages written in a different style (not used to choose settings).

| Model | Test exact match | Intent | Category | Field F1 | Valid-intent rate |
|---|---|---|---|---|---|
| Original, simple prompt | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |
| Original, engineered prompt | 0.512 | 0.658 | 0.720 | 0.689 | 0.916 |
| TF-IDF + logistic regression (no LLM) | 0.971 | 0.971 | 0.994 | 0.983 | 1.000 |
| Fine-tuned (rank 4, 2,997 examples) | 0.992 | 0.992 | 0.998 | 0.995 | 0.998 |

Stress set (exact match): original with engineered prompt 0.519; TF-IDF + logistic regression 0.704; fine-tuned 0.944.