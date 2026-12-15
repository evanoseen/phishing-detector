import json
import pickle
from pathlib import Path

import streamlit as st

from features import normalize, signals

HERE = Path(__file__).parent
st.set_page_config(page_title="Phishing URL Detector", page_icon="🔍", layout="centered")


@st.cache_resource
def load_model():
    return pickle.loads((HERE / "model.pkl").read_bytes())


model = load_model()
metrics = json.loads((HERE / "metrics.json").read_text())

st.title("Phishing URL Detector")
st.write("Paste a link to see if it looks like phishing. The link is only read as text and never opened.")

EXAMPLES = ["github.com/evanoseen", "en.wikipedia.org/wiki/Phishing",
            "paypal-verify.com/login", "netflix-billing-update.com/account"]


def use(example):
    st.session_state.url = example


url = st.text_input("Link to check", key="url", placeholder="example.com/login", max_chars=2000)
st.caption("Or try one of these:")
cols = st.columns(2)
for i, example in enumerate(EXAMPLES):
    cols[i % 2].button(example, on_click=use, args=(example,), use_container_width=True)

if url.strip():
    clean = normalize(url)
    if "." not in clean or " " in clean:
        st.warning("That doesn't look like a link. Try something like example.com/login.")
    else:
        risk = float(model.predict_proba([clean])[0][1])
        if risk >= 0.8:
            st.error(f"**Looks like phishing.** Risk score {risk:.0%}.")
        elif risk >= 0.4:
            st.warning(f"**Not sure.** Risk score {risk:.0%}. Check the sender and the domain before you click.")
        else:
            st.success(f"**No strong signs of phishing.** Risk score {risk:.0%}.")
        st.progress(risk)
        found = signals(url)
        if found:
            st.write("Things to look at in this link:")
            st.markdown("\n".join(f"* {s}" for s in found))

with st.expander("How accurate is it?"):
    st.write(
        f"It was trained on {metrics['train_urls']:,} URLs and gets {metrics['accuracy']:.0%} right on "
        f"{metrics['test_urls']:,} URLs from websites it never saw in training. It catches "
        f"{metrics['recall']:.0%} of phishing links in that test and wrongly flags "
        f"{metrics['false_alarm_rate']:.0%} of safe ones, so treat it as a second opinion."
    )
st.caption("Built by [Evan Oseen](https://www.evanoseen.com) with Python, scikit-learn and Streamlit.")
