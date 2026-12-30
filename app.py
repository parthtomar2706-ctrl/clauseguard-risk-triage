import json
import joblib
import pandas as pd
import streamlit as st

st.set_page_config(page_title="ClauseGuard", layout="wide")
st.title("ClauseGuard — Plain-English SaaS Terms Risk Triage")

vectorizer = joblib.load("tfidf_vectorizer.joblib")
clf = joblib.load("logreg_clause_model.joblib")

threshold = st.slider("Human Review Confidence Threshold", 0.3, 0.95, 0.65, 0.05)

sample_terms = """The Company shall not be liable for any indirect or consequential damages.
Subscription auto-renews annually unless cancelled 60 days prior.
We may share user telemetry with third-party analytics partners."""

raw_text = st.text_area("Paste Terms of Service clauses (one per line):", value=sample_terms, height=180)

PLAIN_ENGLISH = {
    "HIGH_RISK_LIABILITY_RENEWAL": "Watch out: may limit vendor liability or lock in renewals.",
    "DATA_SHARING_PRIVACY": "Watch out: may allow sharing your data outside core service delivery.",
    "STANDARD_TERMS": "Lower priority: appears to be standard operational wording."
}

if st.button("Triage Clauses"):
    clauses = [c.strip() for c in raw_text.splitlines() if c.strip()]
    X = vectorizer.transform(clauses)
    probs = clf.predict_proba(X)
    classes = clf.classes_

    rows = []
    for clause, p in zip(clauses, probs):
        idx = int(p.argmax())
        conf = float(p[idx])
        label = classes[idx]
        action = "Auto-Triaged" if conf >= threshold else "Needs Human Review"
        rows.append({
            "Clause": clause,
            "Risk Tag": label,
            "Confidence": round(conf, 3),
            "Routing": action,
            "Plain-English Note": PLAIN_ENGLISH.get(label, "")
        })

    result_df = pd.DataFrame(rows)
    st.dataframe(result_df, use_container_width=True)

    st.download_button(
        "Download JSON Report",
        data=json.dumps(rows, indent=2),
        file_name="clauseguard_report.json",
        mime="application/json"
    )
    st.download_button(
        "Download Markdown Report",
        data="\n".join(
            f"- **[{r['Routing']}] {r['Risk Tag']} ({r['Confidence']})**: {r['Clause']} — *{r['Plain-English Note']}*"
            for r in rows
        ),
        file_name="clauseguard_report.md",
        mime="text/markdown"
    )
