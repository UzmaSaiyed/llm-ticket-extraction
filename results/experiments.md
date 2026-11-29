# Experiments (validation = 486 messages, stress set = 54 messages)

All runs fine-tune Qwen2.5-1.5B-Instruct with LoRA on Colab T4. Defaults: 2 epochs, learning rate 2e-4, unless the run name says otherwise.

| Run | Training examples | Adapter | Validation exact | Stress exact | Valid-intent (val / stress) |
|---|---|---|---|---|---|
| n108_rank16 | 108 | rank 16 | 0.362 | 0.389 | 0.467 / 0.463 |
| n297_rank16 | 297 | rank 16 | 0.924 | 0.889 | 0.971 / 0.963 |
| n999_rank16 | 999 | rank 16 | 0.992 | 0.870 | 0.998 / 0.944 |
| rank16_lr2e-4_ep2 | 2,997 | rank 16 | 0.996 | 0.926 | 0.998 / 0.963 |
| n2997_rank16_ep1 | 2,997 | rank 16, 1 epoch | 0.994 | 0.926 | 0.998 / 0.963 |
| n2997_rank4 | 2,997 | rank 4 | 0.994 | 0.944 | 0.998 / 0.981 |

## Choosing the final model

The rule was fixed before the test set was used: highest validation score, and when runs are within 2 messages of each other, take the smaller adapter. That picks `n2997_rank4`. The stress set was not used to choose.

## What the runs show

- Data size matters most: 108 examples is not enough (0.362), 297 already reaches 0.924, and 999 reaches 0.992.
- After 999 examples, more data adds little on validation but helps on the different-style stress set.
- Rank 4 matches rank 16 on validation (0.994 against 0.996, a one-message difference), so the smaller adapter was used.
- Training for 1 epoch instead of 2 made almost no difference at rank 16.
