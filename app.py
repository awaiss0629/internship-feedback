import os
import re
import string
import joblib
import numpy as np
import pandas as pd
import streamlit as st

from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.utils import Bunch

st.set_page_config(page_title="Sentiment Analysis of Internship Feedback", page_icon="🧑‍💻", layout="wide")

DEFAULT_DATA_PATH = "internship_feedback_dataset.csv"

def basic_clean(s: str) -> str:
    if not isinstance(s, str):
        return ""
    s = s.lower()
    s = re.sub(r"http\S+|www\.\S+", " ", s)
    s = re.sub(r"@\w+|#\w+", " ", s)
    s = s.translate(str.maketrans("", "", string.punctuation))
    s = re.sub(r"\s+", " ", s).strip()
    return s

@st.cache_data(show_spinner=False)
def load_dataframe(path: str = DEFAULT_DATA_PATH, uploaded=None) -> pd.DataFrame:
    if uploaded is not None:
        return pd.read_csv(uploaded)
    if not os.path.exists(path):
        st.error("CSV not found. Upload a file or place internship_feedback_dataset.csv next to app.py.")
        st.stop()
    return pd.read_csv(path)

def guess_columns(df: pd.DataFrame):
    text_candidates = {"feedback","review","comment","comments","text","content","message"}
    label_candidates = {"label","sentiment","target","class"}
    text_col = None
    label_col = None
    for c in df.columns:
        low = c.strip().lower()
        if text_col is None and low in text_candidates:
            text_col = c
        if label_col is None and low in label_candidates:
            label_col = c
    if text_col is None:
        for c in df.columns:
            if df[c].dtype == "O":
                text_col = c
                break
    return text_col, label_col

def build_model() -> Pipeline:
    return Pipeline([
        ("tfidf", TfidfVectorizer(max_features=20000, ngram_range=(1,2), preprocessor=basic_clean, stop_words="english")),
        ("lr", LogisticRegression(max_iter=1000, C=2.0, class_weight="balanced"))
    ])

def extract_top_terms(pipe: Pipeline, label_names, top_k=20):
    try:
        vec: TfidfVectorizer = pipe.named_steps["tfidf"]
        lr: LogisticRegression = pipe.named_steps["lr"]
        feature_names = np.array(vec.get_feature_names_out())
        coefs = lr.coef_
        results = {}
        if coefs.shape[0] == 1 and len(label_names) == 2:
            pos_idx, neg_idx = 1, 0
            order_pos = np.argsort(coefs[0])[::-1][:top_k]
            order_neg = np.argsort(coefs[0])[:top_k]
            results[label_names[pos_idx]] = pd.DataFrame({"ngram": feature_names[order_pos], "weight": coefs[0][order_pos]})
            results[label_names[neg_idx]] = pd.DataFrame({"ngram": feature_names[order_neg], "weight": coefs[0][order_neg]})
        else:
            for i, name in enumerate(label_names):
                order = np.argsort(coefs[i])[::-1][:top_k]
                results[name] = pd.DataFrame({"ngram": feature_names[order], "weight": coefs[i][order]})
        return results
    except Exception as e:
        st.warning(f"Could not extract top terms: {e}")
        return {}

st.title("🧑‍💻 Sentiment Analysis of Internship Feedback")
st.write("Analyze intern feedback to understand positive and negative sentiments and identify areas for improvement.")

with st.sidebar:
    st.header("Data")
    up = st.file_uploader("Upload CSV (optional)", type=["csv"])
    st.caption("If skipped, the app loads `internship_feedback_dataset.csv` from the working directory using `pd.read_csv`.")

df = load_dataframe(uploaded=up)
st.subheader("Dataset Preview")
try:
    st.dataframe(df.head(20), use_container_width=True)
except Exception:
    st.write(df.head(20))

txt_guess, lbl_guess = guess_columns(df)
if txt_guess is None:
    st.error("Could not detect a text column. Select it below.")
c1, c2 = st.columns(2)
with c1:
    text_col = st.selectbox("Text column", options=list(df.columns), index=(list(df.columns).index(txt_guess) if txt_guess in df.columns else 0))
with c2:
    label_col = st.selectbox("Label column", options=list(df.columns) if lbl_guess is None else list(df.columns), index=(list(df.columns).index(lbl_guess) if lbl_guess in df.columns else 0))

st.markdown("### Train")
X = df[text_col].astype(str).fillna("")
y_raw = df[label_col].astype(str).fillna("")
y_cats = pd.Categorical(y_raw)
y = y_cats.codes
label_names = list(y_cats.categories)
num_labels = len(label_names)

m1, m2, m3 = st.columns(3)
with m1: st.metric("Rows", len(df))
with m2: st.metric("Classes", num_labels)
with m3:
    dist = pd.Series(y).value_counts(normalize=True).sort_index()
    st.metric("Most common class %", f"{(dist.max()*100):.1f}%")

if st.button("Train Logistic Regression"):
    with st.spinner("Training..."):
        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y if num_labels > 1 else None)
        model = build_model()
        model.fit(X_train, y_train)
        preds = model.predict(X_test)
        acc = accuracy_score(y_test, preds)
    st.success(f"Accuracy: {acc:.4f}")
    st.markdown("**Classification Report**")
    st.code(classification_report(y_test, preds, target_names=label_names), language="text")
    st.markdown("**Confusion Matrix**")
    cm = pd.DataFrame(confusion_matrix(y_test, preds, labels=list(range(num_labels))), index=[f"true_{n}" for n in label_names], columns=[f"pred_{n}" for n in label_names])
    st.dataframe(cm, use_container_width=True)
    st.markdown("### Key Phrases Driving Sentiment")
    top = extract_top_terms(model, label_names, top_k=20)
    if top:
        cols = st.columns(min(3, len(top)))
        for (cls, df_terms), slot in zip(top.items(), cols*10):
            with slot:
                st.markdown(f"**{cls}**")
                st.dataframe(df_terms, height=380, use_container_width=True)
    st.session_state["pipeline"] = model
    st.session_state["label_names"] = label_names

st.markdown("---")
st.markdown("### Predict Sentiment")
pipe = st.session_state.get("pipeline")
labels = st.session_state.get("label_names")
user_text = st.text_area("Enter feedback", height=120)
if st.button("Predict") and user_text.strip():
    if pipe is None:
        st.warning("Train the model first.")
    else:
        pred = pipe.predict([user_text])[0]
        probs = pipe.predict_proba([user_text])[0]
        st.write(f"**Prediction:** {labels[pred]}")
        st.write(pd.DataFrame({"label": labels, "probability": probs}))

st.markdown("---")
st.caption("Model: Logistic Regression with TF-IDF")
