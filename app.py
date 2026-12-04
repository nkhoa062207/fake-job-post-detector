import joblib
import numpy as np
import streamlit as st

st.set_page_config(page_title="Fake Job Post Detector", page_icon="🕵️")

EXAMPLES = {
    "suspicious": (
        "Data Entry Clerk - Work From Home. Administrative assistant needed immediately. "
        "Earn up to $5000 per week, no experience required, high school diploma is enough. "
        "Easy money, cash paid daily. Click the link below to apply and send your personal "
        "details to get started today."
    ),
    "legit": (
        "Software Engineer, Web Platform. Our growing digital team builds software for "
        "clients across marketing and e-commerce. You will design and ship new web features, "
        "work closely with product and design, and collaborate with clients. Requirements: "
        "3+ years of experience with JavaScript and Python, strong English communication."
    ),
}


@st.cache_resource
def load_model():
    bundle = joblib.load("model/fake_job_model.joblib")
    return bundle["vectorizer"], bundle["model"]


vec, model = load_model()
words = np.array(vec.get_feature_names_out())

st.title("🕵️ Fake Job Post Detector")
st.write(
    "Paste a job post (title, company info, description, requirements) and the model "
    "will estimate whether it looks like a scam."
)

col1, col2 = st.columns(2)
if col1.button("Try a suspicious example"):
    st.session_state["post"] = EXAMPLES["suspicious"]
if col2.button("Try a legitimate example"):
    st.session_state["post"] = EXAMPLES["legit"]

text = st.text_area("Job post text", key="post", height=250,
                    placeholder="Paste the full job post here...")

if st.button("Check this post", type="primary"):
    if not text.strip():
        st.warning("Paste a job post first.")
    else:
        X = vec.transform([text])
        score = float(model.decision_function(X)[0])

        if score > 0:
            st.error("🚩 This post looks suspicious.")
        else:
            st.success("✅ This post looks legitimate.")
        st.caption(
            f"Model score: {score:.2f} (above 0 is flagged as fake; "
            "the further from 0, the more confident)."
        )

        # Which words pushed the score toward "fake"?
        contributions = X.toarray()[0] * model.coef_[0]
        top = np.argsort(contributions)[::-1][:8]
        flagged = [words[i] for i in top if contributions[i] > 0]
        if flagged:
            st.write("**Words that raised suspicion:** " + ", ".join(flagged))

with st.expander("How does this work?"):
    st.write(
        "A linear SVM trained on the Kaggle Fake Job Postings dataset (about 17,900 posts, "
        "5% fake). Text is converted to TF-IDF features. On held-out test data it reached "
        "0.91 precision and 0.85 recall on fake posts (F1 0.88)."
    )
    st.write(
        "Limitations: it learned from one dataset, some patterns are tied to specific "
        "companies in that data, and it can't verify whether a company is real. "
        "Use it as a screening aid, not a verdict."
    )
