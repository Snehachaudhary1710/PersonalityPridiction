# 🧠 MBTI Personality Prediction using Social Media Posts  

Predict your **MBTI personality type** from a short text or social media post using Natural Language Processing (NLP) and Machine Learning.  
This project uses **TF-IDF vectorization** + **Neural Network / Logistic Regression model** to analyze writing patterns and predict the top 3 possible MBTI types.

---

## 🌟 Project Overview

This project reads a user's **social media-style post** and predicts their **MBTI personality type** (e.g., INFP, ENTP, ISTJ).  
The model has been trained on MBTI-labeled text data and can capture writing patterns that reflect personality traits.

The app provides:
- 🧩 Clean, attractive UI built with **Streamlit**
- 🔍 **Top 3 personality predictions** with confidence scores
- 💬 **Brief descriptions** of each MBTI type
- 📊 **Bar graph visualization** of prediction probabilities

---

## ⚙️ Technologies Used

| Category | Tools / Libraries |
|-----------|------------------|
| Language | Python 🐍 |
| Framework | Streamlit 🌈 |
| NLP | NLTK, Scikit-learn |
| Visualization | Matplotlib |
| Model Saving | Joblib |
| Version Control | Git + GitHub |

---

## 🧬 How It Works

### 🗒️ User Input  
The user types a post (like a tweet or caption).

---

### 🧹 Text Cleaning  
- URLs, mentions, punctuation, and stopwords are removed.  
- The text is converted to lowercase and tokenized.

---

### 🔡 Feature Extraction  
- **TF-IDF (Word-level + Character-level)** representation  
- Combined into a **sparse feature vector**

---

### 🤖 Prediction  
- The trained model outputs probabilities for **16 MBTI personality types**  
- **Top 3 types** are displayed with confidence percentages and short descriptions

---

### 📊 Visualization  
- Confidence levels are displayed in an **interactive bar chart**
  <img width="1052" height="836" alt="Screenshot (179)" src="https://github.com/user-attachments/assets/31592354-48ea-442d-aacd-92570e53e1d6" />


---

## 💡 Example Output

**Input:**  
> "I enjoy spending quiet evenings reading and reflecting on ideas."

**Predicted Types:**

| MBTI | Confidence | Description |
|------|-------------|-------------|
| **INTP** | 43.2% | 💭 The Thinker — Curious and inventive with a love for abstract theories |
| **INFJ** | 31.5% | 🌙 The Advocate — Idealistic and empathetic, values meaning and purpose |
| **INTJ** | 18.7% | 🧠 The Mastermind — Strategic, logical, and loves solving complex problems |

---

## 🖼️ UI Preview  

<img width="1247" height="833" alt="Screenshot (178)" src="https://github.com/user-attachments/assets/bd264e78-8b27-4c79-a22c-ab402ea66215" />

---

## ☁️ Deployment  

The app is deployed using **Streamlit Community Cloud**.  
You can check it live here 👇  
🔗 [https://personalitypridiction-rpgjzz83iuepm4uco3lkxr.streamlit.app/]

---

## 🧑‍💻 Developer  

**👩‍💻 Sneha Chaudhary**  
💙 Neural Network Project — Personality Prediction using Social Media Posts  
📍 India  

---

## ⭐ Future Improvements  

- 🔗 Integrate **real social media APIs** (e.g., Twitter, Reddit)  
- 🧠 Use **Transformer models** (like BERT or RoBERTa) for better accuracy  
- 💬 Add **emotion detection** or **sentiment correlation**  
- 📊 Create **personality dashboards** for users  
