# ClauseGuard - Plain-English Risk Triage for Public SaaS Terms

Plain-English risk triage for SaaS Terms of Service using LEDGAR, TF-IDF + Logistic Regression, confidence thresholding, and Streamlit.

**Live Demo:** [https://clauseguard-risk-triage.streamlit.app/](https://clauseguard-risk-triage.streamlit.app/)

## Baseline Metrics (threshold 0.65)
- **Macro-F1:** 0.8213
- **Accuracy:** 0.84 (799 validation clauses)
- **Auto-routed:** 54.7% | **Human review:** 45.3%
- **p95 Inference Latency:** 3.97 ms / clause

## Per-Class Classification Report

| Class | Precision | Recall | F1-score | Support |
| --- | --- | --- | --- | --- |
| DATA_SHARING_PRIVACY | 0.80 | 0.86 | 0.83 | 171 |
| HIGH_RISK_LIABILITY_RENEWAL | 0.71 | 0.80 | 0.75 | 153 |
| STANDARD_TERMS | 0.91 | 0.85 | 0.88 | 475 |

## Quickstart
```bash
pip install -r requirements.txt
streamlit run app.py
