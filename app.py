import streamlit as st
import joblib
import re
import string
import nltk
import numpy as np
import matplotlib.pyplot as plt
from scipy.sparse import hstack

# ---------------- Load Stopwords ----------------
nltk.download('stopwords', quiet=True)
from nltk.corpus import stopwords
STOPWORDS = set(stopwords.words("english"))

# ---------------- Load Model ----------------
@st.cache_resource
def load_model():
    clf = joblib.load("optimized_mbti_model.joblib")
    tfidf_char = joblib.load("optimized_tfidf_char_vectorizer.joblib")
    tfidf_word = joblib.load("optimized_tfidf_word_vectorizer.joblib")
    le = joblib.load("optimized_label_encoder.joblib")
    return clf, tfidf_char, tfidf_word, le

clf, tfidf_char, tfidf_word, le = load_model()

# ---------------- Text Cleaning ----------------
def clean_text(text):
    text = text.lower()
    text = re.sub(r"http\S+|www\S+|https\S+", " ", text)
    text = re.sub(r"@\w+", " ", text)
    text = text.translate(str.maketrans("", "", string.punctuation))
    tokens = [t for t in text.split() if t.isalpha() and t not in STOPWORDS]
    return " ".join(tokens)

def predict_personality(post, top_k=3):
    clean = clean_text(post)
    X_word = tfidf_word.transform([clean])
    X_char = tfidf_char.transform([clean])
    X = hstack([X_word, X_char])
    probs = clf.predict_proba(X)[0]
    classes = le.classes_
    top_k_idx = np.argsort(probs)[::-1][:top_k]
    return [(classes[i], probs[i]) for i in top_k_idx]


# ---------------- MBTI Descriptions ----------------
MBTI_INFO = {
    "INTJ": ("🧠 The Mastermind", "Strategic, logical, and loves solving complex problems."),
    "INTP": ("💭 The Thinker", "Curious and inventive with a love for abstract theories."),
    "ENTJ": ("🦁 The Commander", "Bold leader who enjoys challenges and structure."),
    "ENTP": ("⚡ The Debater", "Quick-witted, creative, and loves to argue ideas."),
    "INFJ": ("🌙 The Advocate", "Idealistic and empathetic, deeply values meaning and purpose."),
    "INFP": ("🎨 The Mediator", "Imaginative, emotional, and guided by strong personal values."),
    "ENFJ": ("🌟 The Protagonist", "Charismatic and inspiring, often a natural motivator."),
    "ENFP": ("🔥 The Campaigner", "Energetic, social, and passionate about new experiences."),
    "ISTJ": ("📘 The Inspector", "Responsible, organized, and values traditions."),
    "ISFJ": ("💐 The Defender", "Caring and dedicated, loves to protect and support others."),
    "ESTJ": ("🏛️ The Executive", "Practical, efficient, and a strong sense of duty."),
    "ESFJ": ("💞 The Consul", "Warm-hearted and sociable, loves harmony in relationships."),
    "ISTP": ("🛠️ The Virtuoso", "Analytical, hands-on, and enjoys figuring out how things work."),
    "ISFP": ("🎶 The Adventurer", "Artistic, sensitive, and spontaneous with a love for freedom."),
    "ESTP": ("🚀 The Dynamo", "Energetic, bold, and loves taking action."),
    "ESFP": ("🎉 The Entertainer", "Fun-loving, lively, and brings joy to others.")
}


# ---------------- Streamlit Page Config ----------------
st.set_page_config(
    page_title="MBTI Personality Predictor",
    page_icon="🧠",
    layout="wide",
)

# ---------------- Custom CSS ----------------
st.markdown("""
<style>
body {
    font-family: 'Poppins', sans-serif;
    background: linear-gradient(135deg, #E3F2FD 0%, #BBDEFB 100%);
    color: #0D47A1;
}
.main-title {
    text-align: center;
    font-size: 2.8em;
    font-weight: 700;
    margin-bottom: 5px;
    color: #0D47A1;
}
.subtitle {
    text-align: center;
    font-size: 1.1em;
    color: #1565C0;
    margin-bottom: 25px;
}
.result-card {
    background: white;
    padding: 25px;
    border-radius: 15px;
    box-shadow: 0px 4px 20px rgba(0,0,0,0.1);
    margin-top: 20px;
    text-align: center;
}
.footer {
    text-align: center;
    color: gray;
    font-size: 0.9em;
    margin-top: 50px;
}
.stButton>button {
    background-color: #1976D2;
    color: white;
    font-weight: 600;
    border-radius: 10px;
    padding: 10px 20px;
    transition: 0.3s;
}
.stButton>button:hover {
    background-color: #0D47A1;
}
</style>
""", unsafe_allow_html=True)

# ---------------- Title ----------------
st.markdown("<div class='main-title'>🧠 MBTI Personality Predictor</div>", unsafe_allow_html=True)
st.markdown("<div class='subtitle'>Discover your personality type based on your social media writing style 💬</div>", unsafe_allow_html=True)

# ---------------- Input Section ----------------
col1, col2, col3 = st.columns([1, 2, 1])
with col2:
    user_post = st.text_area(
        "🗨️ Write or paste your social media post here:",
        height=150,
        placeholder="Example: I love spending time alone, reading about new ideas, and reflecting deeply."
    )

    if st.button("🔍 Predict My Personality"):
        if user_post.strip():
            with st.spinner("🧩 Analyzing your personality traits..."):
                predictions = predict_personality(user_post, top_k=3)

            st.markdown("<div class='result-card'>", unsafe_allow_html=True)
            st.subheader("✨ Top 3 Predicted MBTI Types")

            for p in predictions:
                st.markdown(f"**{p[0]}** → 🎯 {p[1]*100:.2f}%")

            # Visualization
            st.write("")
            st.subheader("📊 Probability Distribution")
            labels, values = zip(*predictions)
            fig, ax = plt.subplots(figsize=(6,3))
            bars = ax.bar(labels, [v*100 for v in values], color=['#64B5F6','#42A5F5','#1E88E5'])
            ax.set_ylim(0, 100)
            ax.set_ylabel("Confidence (%)")
            ax.set_xlabel("MBTI Type")

            for bar in bars:
                height = bar.get_height()
                ax.text(bar.get_x() + bar.get_width()/2, height + 1, f"{height:.1f}%", ha='center', color='#0D47A1', fontweight='bold')

            st.pyplot(fig)
            st.markdown("</div>", unsafe_allow_html=True)
        else:
            st.warning("⚠️ Please enter some text before prediction.")


# ---------------- MBTI Info Section ----------------
st.markdown("---")
st.subheader("💡 Learn About All 16 MBTI Personality Types")

with st.expander("📚 Click to View All Personality Descriptions"):
    cols = st.columns(2)  # Two-column layout
    i = 0
    for mbti, (emoji, desc) in MBTI_INFO.items():
        with cols[i % 2]:
            st.markdown(f"""
            <div style='background-color:#FFFFFF; border-radius:15px; padding:15px; margin-bottom:15px;
                        box-shadow:0px 2px 10px rgba(0,0,0,0.08);'>
                <h4 style='color:#0D47A1;'>{emoji} <b>{mbti}</b></h4>
                <p style='color:#1565C0; margin-top:-5px;'>{desc}</p>
            </div>
            """, unsafe_allow_html=True)
        i += 1


# ---------------- Footer ----------------
st.markdown("<div class='footer'>Developed by <b>Sneha 💙</b> | Neural Network Project | Powered by Streamlit 🚀</div>", unsafe_allow_html=True)
