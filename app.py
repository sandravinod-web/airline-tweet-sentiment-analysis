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


st.set_page_config(page_title="Airline Tweet Sentiment", page_icon="✈️")
st.title("✈️ Airline Tweet Sentiment")
st.write("Type a tweet about an airline and the model predicts whether it is "
         "**negative, neutral or positive**.")

try:
    bundle = load()
except FileNotFoundError:
    st.error("sentiment_model.joblib not found. Run the notebook first and put the "
             "downloaded file in the same folder as app.py.")
    st.stop()

vectorizer, models = bundle["vectorizer"], bundle["models"]
model_name = st.selectbox("Model", list(models.keys()))
examples = {
    "Choose an example...": "",
    "Happy customer": "Thanks for the smooth flight and the friendly crew!",
    "Delay complaint": "Flight delayed 4 hours and nobody is telling us anything",
    "Neutral question": "What time does the flight to Denver leave?",
    "Lost baggage": "Not happy, you lost my bag again",
}
choice = st.selectbox("Try an example", list(examples.keys()))
tweet = st.text_area("Tweet", value=examples[choice], height=110)

if st.button("Predict sentiment", type="primary"):
    cleaned = clean_text(tweet)
    if not cleaned:
        st.warning("Please enter a tweet with some words in it.")
    else:
        model = models[model_name]
        X = vectorizer.transform([cleaned])
        label = model.predict(X)[0]
        icon = {"negative": "😠", "neutral": "😐", "positive": "😊"}[label]
        st.subheader(f"{icon} {label.capitalize()}")
        if hasattr(model, "predict_proba"):
            probs = dict(zip(model.classes_, model.predict_proba(X)[0]))
            st.bar_chart(probs)
        with st.expander("What the model saw after preprocessing"):
            st.code(cleaned)
