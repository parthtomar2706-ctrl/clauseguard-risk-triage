# ClauseGuard - Plain-English Risk Triage for Public SaaS Terms

Plain-English risk triage for SaaS Terms of Service using semantic LEDGAR clause bucketing, TF-IDF + Logistic Regression, confidence thresholding, and Streamlit.

**Live Demo:** [https://clauseguard-risk-triage.streamlit.app/](https://clauseguard-risk-triage.streamlit.app/)

## Baseline Metrics (threshold 0.65)
- **Macro-F1:** 0.8348
- **Accuracy:** 0.96 (1,596 validation clauses)
- **Auto-routed:** 93.6% | **Human review:** 6.4%
- **p95 Inference Latency:** 3.83 ms / clause

## Per-Class Classification Report

| Class | Precision | Recall | F1-score | Support |
| --- | --- | --- | --- | --- |
| DATA_SHARING_PRIVACY | 0.73 | 0.86 | 0.79 | 50 |
| HIGH_RISK_LIABILITY_RENEWAL | 0.62 | 0.90 | 0.74 | 59 |
| STANDARD_TERMS | 0.99 | 0.97 | 0.98 | 1487 |

## Quickstart
```bash
pip install -r requirements.txt
streamlit run app.py
