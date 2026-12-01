# Classic ML vs fine-tuned transformer (Banking77 test set)

Latency is measured on a CPU, one query at a time, because that is how the API serves requests.
Coverage columns use the API's confidence threshold (0.35).

| Model | Accuracy | Macro F1 | CPU latency per query (ms) | Size (MB) | Train time (s) | Auto-handled | Accuracy on auto-handled |
|---|---|---|---|---|---|---|---|
| tfidf_logreg (deployed) | 0.916 | 0.916 | 8.57 | 24.0 | 45.0 | 95.4% | 93.7% |
| tfidf_linear_svm | 0.912 | 0.912 | 1.95 | 24.0 | 4.1 | n/a | n/a |
| distilbert-base-uncased | 0.919 | 0.919 | 56.28 | 268.8 | 199.1 (Tesla T4) | 99.0% | 92.6% |

**Summary:** distilbert-base-uncased changes accuracy by +0.4 points over tfidf_logreg, is 7x slower per query on CPU and 11.2x larger on disk.
