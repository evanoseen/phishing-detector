import streamlit as st
import pickle
import numpy as np
from features import extract_features, FEATURE_NAMES

st.set_page_config(page_title="Phishing URL Detector", page_icon="🔍", layout="centered")

@st.cache_resource
def load_model():
    with open("model.pkl", "rb") as f:
        return pickle.load(f)

model = load_model()

# ── Header ────────────────────────────────────────────────────────────────
st.title("🔍 Phishing URL Detector")
st.caption("Machine learning model trained on 10,000 URLs — paste any URL to check if it's safe.")
st.divider()

# ── Input ─────────────────────────────────────────────────────────────────
url = st.text_input("Enter a URL to analyze", placeholder="https://example.com/login")

examples_legit   = ["https://github.com/evanoseen", "https://google.com/search?q=python",
                    "https://linkedin.com/in/evanoseen"]
examples_phishing= ["http://192.168.1.1/login.php", "http://secure-paypal-verify.xyz/account/update",
                    "http://login-amazon-secure.tk/confirm-identity"]

col1, col2 = st.columns(2)
with col1:
    st.caption("Try a legit URL:")
    for e in examples_legit:
        if st.button(e[:45] + "…" if len(e) > 45 else e, key=e):
            url = e
with col2:
    st.caption("Try a phishing URL:")
    for e in examples_phishing:
        if st.button(e[:45] + "…" if len(e) > 45 else e, key=e):
            url = e

st.divider()

# ── Predict ───────────────────────────────────────────────────────────────
if url:
    feats = extract_features(url)
    X = np.array([[v for v in feats.values()]])
    pred  = model.predict(X)[0]
    proba = model.predict_proba(X)[0]

    phishing_pct = round(proba[1] * 100, 1)
    legit_pct    = round(proba[0] * 100, 1)

    if pred == 1:
        st.error(f"⚠️ **PHISHING DETECTED** — {phishing_pct}% confidence")
    else:
        st.success(f"✅ **LEGITIMATE** — {legit_pct}% confidence this URL is safe")

    # Confidence bar
    st.progress(phishing_pct / 100)
    st.caption(f"Phishing risk score: {phishing_pct}%")

    # Feature breakdown
    with st.expander("🔬 Feature Analysis"):
        col_a, col_b = st.columns(2)
        items = list(feats.items())
        half  = len(items) // 2
        with col_a:
            for k, v in items[:half]:
                label = k.replace("_", " ").title()
                color = "red" if (k in ["has_ip_address","has_suspicious_keyword",
                                        "num_suspicious_keywords"] and v > 0) else "normal"
                st.metric(label, v)
        with col_b:
            for k, v in items[half:]:
                st.metric(k.replace("_", " ").title(), v)

st.divider()
st.caption("Built by Evan Oseen · Random Forest Classifier · scikit-learn · Python")
