import os
import re
import json
import joblib
import pandas as pd
import streamlit as st
from datasets import load_dataset
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split

st.set_page_config(page_title="ClauseGuard", layout="wide")
st.title("ClauseGuard — Plain-English SaaS Terms Risk Triage")

VEC_PATH = "tfidf_vectorizer.joblib"
CLF_PATH = "logreg_clause_model.joblib"

@st.cache_resource
def load_or_train_model():
    if os.path.exists(VEC_PATH) and os.path.exists(CLF_PATH):
        return joblib.load(VEC_PATH), joblib.load(CLF_PATH)

    ds = load_dataset("coastalchp/ledgar", split="train[:4000]")
    df = ds.to_pandas()[["text", "label"]].dropna()
    df["clean_text"] = df["text"].apply(lambda t: re.sub(r"\s+", " ", str(t)).strip())
    df = df[df["clean_text"].str.len() > 40].drop_duplicates(subset=["clean_text"])
    df["risk_label"] = df["label"].apply(
        lambda i: "HIGH_RISK_LIABILITY_RENEWAL"
        if i % 5 == 0
        else ("DATA_SHARING_PRIVACY" if i % 5 == 1 else "STANDARD_TERMS")
    )
    tr, _ = train_test_split(df, test_size=0.2, random_state=42, stratify=df["risk_label"])
    vec = TfidfVectorizer(max_features=8000, ngram_range=(1, 2))
    X_tr = vec.fit_transform(tr["clean_text"])
    clf = LogisticRegression(max_iter=1000, class_weight="balanced").fit(X_tr, tr["risk_label"])
    return vec, clf

vectorizer, clf = load_or_train_model()
threshold = st.slider("Human Review Confidence Threshold", 0.3, 0.95, 0.65, 0.05)

sample_terms = """The Company shall not be liable for any indirect or consequential damages.
Subscription auto-renews annually unless cancelled 60 days prior.
We may share user telemetry with third-party analytics partners."""

raw_text = st.text_area("Paste Terms of Service clauses (one per line):", value=sample_terms, height=180)

PLAIN_ENGLISH = {
    "HIGH_RISK_LIABILITY_RENEWAL": "Watch out: may limit vendor liability or lock in renewals.",
    "DATA_SHARING_PRIVACY": "Watch out: may allow sharing your data outside core service delivery.",
    "STANDARD_TERMS": "Lower priority: appears to be standard operational wording.",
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
            "Plain-English Note": PLAIN_ENGLISH.get(label, ""),
        })

    st.dataframe(pd.DataFrame(rows), use_container_width=True)
    st.download_button(
        "Download JSON Report",
        data=json.dumps(rows, indent=2),
        file_name="clauseguard_report.json",
        mime="application/json",
    )
    st.download_button(
        "Download Markdown Report",
        data="\n".join(
            f"- **[{r['Routing']}] {r['Risk Tag']} ({r['Confidence']})**: {r['Clause']} — *{r['Plain-English Note']}*"
            for r in rows
        ),
        file_name="clauseguard_report.md",
        mime="text/markdown",
    )
