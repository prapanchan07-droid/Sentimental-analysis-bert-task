# Evaluation summary

Model: fine-tuned bert-base-uncased. Test samples: 12,284. Evaluated: 2026-12-18T22:05:38.

| Metric | Value |
|---|---|
| Accuracy | 0.7026 |
| Macro precision | 0.6935 |
| Macro recall (official TweetEval metric) | 0.7096 |
| Macro F1 | 0.7005 |
| Weighted precision | 0.7044 |
| Weighted recall | 0.7026 |
| Weighted F1 | 0.7026 |
| Majority-class baseline accuracy | 0.4833 |

```
              precision    recall  f1-score   support

    Negative     0.7132    0.7399    0.7263      3972
     Neutral     0.7223    0.6719    0.6962      5937
    Positive     0.6451    0.7171    0.6792      2375

    accuracy                         0.7026     12284
   macro avg     0.6935    0.7096    0.7005     12284
weighted avg     0.7044    0.7026    0.7026     12284

```