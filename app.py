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
