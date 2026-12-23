
import streamlit as st
import joblib
import re
import numpy as np
from sklearn.metrics.pairwise import cosine_similarity

# -----------------------------
# Page configuration
# -----------------------------
st.set_page_config(
    page_title="ICD-10-CM Recommendation System",
    page_icon="🏥",
    layout="wide"
)

# -----------------------------
# Load saved system files
# -----------------------------
@st.cache_resource
def load_system():
    tfidf = joblib.load("icd10_system/tfidf_vectorizer.pkl")
    code_vectors = joblib.load("icd10_system/code_vectors.pkl")
    codes = joblib.load("icd10_system/icd_codes.pkl")
    code_descriptions = joblib.load("icd10_system/code_descriptions.pkl")
    return tfidf, code_vectors, codes, code_descriptions

tfidf, code_vectors, codes, code_descriptions = load_system()

# -----------------------------
# Text preprocessing
# -----------------------------
def preprocess_text(text):
    text = str(text).lower()
    text = re.sub(r"([.!?])(?=[a-z])", r"\1 ", text)
    text = re.sub(r"\s+", " ", text)
    return text.strip()

# -----------------------------
# Recommendation function
# -----------------------------


def recommend_icd_codes(clinical_text, top_n=5):

    processed_text = preprocess_text(clinical_text)
    input_vector = tfidf.transform([processed_text])

    # Similarity with ICD code vectors
    similarities = cosine_similarity(
        input_vector, code_vectors
    ).flatten()

    # Similarity with ICD descriptions
    description_texts = [
        preprocess_text(code_descriptions.get(code, ""))
        for code in codes
    ]

    description_vectors = tfidf.transform(description_texts)

    description_similarities = cosine_similarity(
        input_vector, description_vectors
    ).flatten()

    # Combine both scores
    final_scores = (
        0.7 * similarities +
        0.3 * description_similarities
    )

    top_indices = np.argsort(final_scores)[::-1][:top_n]

    results = []

    for idx in top_indices:
        code = codes[idx]

        results.append({
            "ICD-10-CM Code": code,
            "Description": code_descriptions.get(
                code, "Description not available"
            ),
            "Similarity Score": round(
                float(final_scores[idx]), 4
            )
        })

    return results

# -----------------------------
# Interface
# -----------------------------
st.title("ICD-10-CM Recommendation System")

st.write(
    "Enter a clinical description to receive "
    "the five most similar ICD-10-CM code suggestions."
)

st.divider()

clinical_text = st.text_area(
    "Clinical Description",
    placeholder="Enter patient symptoms, medical history, and diagnostic findings...",
    height=200
)

if st.button("Recommend ICD-10-CM Codes", type="primary"):

    if not clinical_text.strip():
        st.warning("Please enter a clinical description.")

    else:
        with st.spinner("Finding similar ICD-10-CM codes..."):

            recommendations = recommend_icd_codes(
                clinical_text, top_n=5
            )

        st.subheader("Recommended ICD-10-CM Codes")

        for i, result in enumerate(recommendations, 1):

            st.markdown(f"### {i}. {result['ICD-10-CM Code']}")

            st.write(
                f"**Description:** {result['Description']}"
            )

            st.progress(result["Similarity Score"])

            st.caption(
                f"Similarity score: "
                f"{result['Similarity Score']:.4f}"
            )

st.divider()

st.caption(
    "Educational and decision-support prototype only. "
    "Recommendations require review by a qualified medical coder."
)
