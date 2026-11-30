# Model comparison (Banking77 test set, 3,079 queries, 77 intents)

| Model | Accuracy | Macro F1 | Latency per query (ms) | Model size (MB) | Train time (s) |
|---|---|---|---|---|---|
| tfidf_logreg (deployed) | 0.916 | 0.916 | 1.45 | 24.0 | 24.6 |
| tfidf_linear_svm | 0.912 | 0.912 | 1.4 | 24.0 | 3.2 |

## Confidence threshold trade-off (deployed model)

Tickets below the threshold go to a human. The API uses 0.35.

| Threshold | Share auto-handled | Accuracy on auto-handled |
|---|---|---|
| 0.0 | 100.0% | 91.6% |
| 0.2 | 98.9% | 92.2% |
| 0.35 | 95.4% | 93.7% |
| 0.5 | 90.8% | 95.7% |
| 0.7 | 81.5% | 98.0% |

## Most common confusions (deployed model)

| True intent | Predicted as | Count |
|---|---|---|
| balance_not_updated_after_bank_transfer | transfer_not_received_by_recipient | 4 |
| why_verify_identity | unable_to_verify_identity | 4 |
| top_up_failed | top_up_reverted | 4 |
| unable_to_verify_identity | why_verify_identity | 4 |
| virtual_card_not_working | get_disposable_virtual_card | 4 |
| verify_my_identity | why_verify_identity | 4 |
| pending_top_up | top_up_failed | 4 |
| disposable_card_limits | getting_virtual_card | 3 |
