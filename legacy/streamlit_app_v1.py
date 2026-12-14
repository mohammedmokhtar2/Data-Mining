
import streamlit as st
import pandas as pd
import numpy as np
import re

from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS, TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity


# -----------------------------
# 1. Page Configuration
# -----------------------------

st.set_page_config(
    page_title="NewsSim",
    page_icon="📰",
    layout="wide"
)


# -----------------------------
# 2. Load and Prepare Dataset
# -----------------------------

@st.cache_resource
def load_data():

    df = pd.read_csv("data/bbc-text.csv")

    df = df.drop_duplicates(subset="text").reset_index(drop=True)

    stop_words = set(ENGLISH_STOP_WORDS)

    def preprocess(text):
        text = str(text).lower()
        tokens = re.findall(r"\b[a-z]+\b", text)

        tokens = [
            word for word in tokens
            if word not in stop_words
        ]

        return tokens

    df["tokens"] = df["text"].apply(preprocess)

    df["clean_text"] = df["tokens"].apply(
        lambda tokens: " ".join(tokens)
    )

    vectorizer = TfidfVectorizer()

    tfidf_matrix = vectorizer.fit_transform(
        df["clean_text"]
    )

    return df, vectorizer, tfidf_matrix


df, tfidf, tfidf_matrix = load_data()


# -----------------------------
# 3. Similarity Functions
# -----------------------------

def cosine_search(article, top_n):

    tokens = re.findall(r"\b[a-z]+\b", article.lower())

    stop_words = set(ENGLISH_STOP_WORDS)

    tokens = [
        word for word in tokens
        if word not in stop_words
    ]

    cleaned_article = " ".join(tokens)

    user_vector = tfidf.transform([cleaned_article])

    scores = cosine_similarity(
        user_vector,
        tfidf_matrix
    ).flatten()

    return scores


def jaccard_search(article, top_n):

    stop_words = set(ENGLISH_STOP_WORDS)

    user_words = set(
        word for word in re.findall(
            r"\b[a-z]+\b", article.lower()
        )
        if word not in stop_words
    )

    scores = []

    for words in df["tokens"]:

        article_words = set(words)

        intersection = len(user_words & article_words)
        union = len(user_words | article_words)

        score = intersection / union if union else 0

        scores.append(score)

    return np.array(scores)


# -----------------------------
# 4. User Interface
# -----------------------------

st.title("📰 NewsSim")
st.subheader("News Article Similarity Analyzer")

st.write(
    "Find the most similar news articles using "
    "Cosine Similarity and Jaccard Similarity."
)

st.divider()

st.write("### Enter Your News Article")

user_article = st.text_area(
    "Paste your article here:",
    height=200,
    placeholder="Enter your news article..."
)

col1, col2 = st.columns(2)

with col1:
    algorithm = st.selectbox(
        "Choose Similarity Algorithm",
        ["Cosine Similarity", "Jaccard Similarity"]
    )

with col2:
    top_n = st.slider(
        "Number of Results",
        min_value=1,
        max_value=10,
        value=5
    )

if st.button("🔍 Search Similar News", type="primary"):

    if not user_article.strip():

        st.warning("Please enter a news article first.")

    else:

        if algorithm == "Cosine Similarity":
            scores = cosine_search(user_article, top_n)

        else:
            scores = jaccard_search(user_article, top_n)

        top_indices = np.argsort(scores)[-top_n:][::-1]

        st.divider()

        st.success(f"Found {len(top_indices)} similar articles!")

        st.write("### Search Results")

        for rank, index in enumerate(top_indices, start=1):

            article = df.iloc[index]

            score = scores[index] * 100

            with st.container(border=True):

                st.markdown(f"### {rank}. {article['category'].title()}")

                st.progress(float(scores[index]))

                st.write(f"**Similarity Score:** {score:.2f}%")

                st.write(article["text"][:500] + "...")

                with st.expander("Read Full Article"):
                    st.write(article["text"])

st.divider()

st.caption(
    f"NewsSim | Dataset: {len(df)} unique articles | "
    f"Features: {tfidf_matrix.shape[1]}"
)
