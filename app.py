"""Streamlit demo: Airline Tweet Sentiment Analysis.
Run:  streamlit run app.py
Needs sentiment_model.joblib (created by the notebook) in the same folder.
"""
import html, re, unicodedata
import joblib
import nltk
import streamlit as st
from nltk.corpus import stopwords
from nltk.stem import SnowballStemmer
from nltk.tokenize import TweetTokenizer

nltk.download("stopwords", quiet=True)

stop_words = set(stopwords.words("english")) - {"no", "nor", "not"}
tk = TweetTokenizer(reduce_len=True)
stemmer = SnowballStemmer("english")
CONTRACTIONS = {"n't": " not", "'re": " are", "'m": " am", "'ll": " will",
                "'ve": " have", "'d": " would", "'s": ""}


def clean_text(text):
    """Same preprocessing as the notebook (must stay identical)."""
    text = html.unescape(text)
    text = re.sub(r"<.*?>", " ", text)
    text = unicodedata.normalize("NFKD", text).encode("ascii", "ignore").decode("ascii")
    for short, full in CONTRACTIONS.items():
        text = text.replace(short, full)
    text = re.sub(r"http\S+|www\S+", " ", text)
    text = re.sub(r"@\w+", " ", text)
    text = re.sub(r"[^A-Za-z\s]", " ", text)
    text = text.lower()
    text = re.sub(r"\s+", " ", text).strip()
    tokens = [w for w in tk.tokenize(text) if w not in stop_words and len(w) > 2]
    return " ".join(stemmer.stem(w) for w in tokens)


@st.cache_resource
def load():
    return joblib.load("sentiment_model.joblib")


st.set_page_config(page_title="Airline Tweet Sentiment", page_icon="✈️", layout="wide")
st.markdown(
    "<style>.block-container{padding-top:2.5rem;padding-bottom:0.5rem;}"
    "h3{margin-bottom:0;}</style>", unsafe_allow_html=True)

COLORS = {"negative": "#C0392B", "neutral": "#7F8C8D", "positive": "#27AE60"}
ICONS = {"negative": "😠", "neutral": "😐", "positive": "😊"}

st.markdown("### ✈️ Airline Tweet Sentiment")
st.caption("Type a tweet about an airline and the model predicts whether it is "
           "negative, neutral or positive.")

try:
    bundle = load()
except FileNotFoundError:
    st.error("sentiment_model.joblib not found. Run the notebook first and put the "
             "downloaded file in the same folder as app.py.")
    st.stop()

vectorizer, models = bundle["vectorizer"], bundle["models"]
examples = {
    "Choose an example...": "",
    "Happy customer": "Thanks for the smooth flight and the friendly crew!",
    "Delay complaint": "Flight delayed 4 hours and nobody is telling us anything",
    "Neutral question": "What time does the flight to Denver leave?",
    "Lost baggage": "Not happy, you lost my bag again",
}

left, right = st.columns([1.1, 1], gap="large")

with left:
    c1, c2 = st.columns(2)
    model_name = c1.selectbox("Model", list(models.keys()))
    choice = c2.selectbox("Try an example", list(examples.keys()))
    tweet = st.text_area("Tweet", value=examples[choice], height=100)
    predict = st.button("Predict sentiment", type="primary")

cleaned = clean_text(tweet) if predict else ""

with left:
    if predict and cleaned:
        st.markdown("**What every model says**")
        X_all = vectorizer.transform([cleaned])
        rows = ["| Model | Prediction | Confidence |", "|---|---|---|"]
        for name, m in models.items():
            lab = m.predict(X_all)[0]
            conf = f"{m.predict_proba(X_all)[0].max():.0%}" if hasattr(m, "predict_proba") else "-"
            rows.append(f"| {name} | {ICONS[lab]} {lab} | {conf} |")
        st.markdown("\n".join(rows))

with right:
    if predict and not cleaned:
        st.warning("Please enter a tweet with some words in it.")
    elif predict:
        model = models[model_name]
        X = vectorizer.transform([cleaned])
        label = model.predict(X)[0]
        probs = dict(zip(model.classes_, model.predict_proba(X)[0])) if hasattr(model, "predict_proba") else {}
        conf = f"Confidence {max(probs.values()):.0%}" if probs else ""
        st.markdown(
            f"<div style='background:{COLORS[label]};color:white;border-radius:14px;"
            f"padding:16px 22px;margin-bottom:14px'>"
            f"<div style='font-size:0.85rem;opacity:0.85'>Predicted sentiment ({model_name})</div>"
            f"<div style='font-size:2.2rem;font-weight:700;line-height:1.2'>{ICONS[label]} {label.capitalize()}</div>"
            f"<div style='font-size:0.95rem;opacity:0.9'>{conf}</div></div>",
            unsafe_allow_html=True)
        for cls in ["negative", "neutral", "positive"]:
            p = float(probs.get(cls, 0))
            st.markdown(
                f"<div style='display:flex;align-items:center;gap:10px;margin:4px 0'>"
                f"<div style='width:70px;font-size:0.9rem'>{cls}</div>"
                f"<div style='flex:1;background:rgba(128,128,128,0.25);border-radius:6px;height:14px'>"
                f"<div style='width:{p*100:.0f}%;background:{COLORS[cls]};height:14px;border-radius:6px'></div></div>"
                f"<div style='width:42px;text-align:right;font-size:0.9rem'>{p:.0%}</div></div>",
                unsafe_allow_html=True)
        st.caption("What the model saw after preprocessing:")
        st.code(cleaned, language=None)
    else:
        st.info("Choose a model, type or pick a tweet, then click **Predict sentiment**.")
