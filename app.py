import os
import json
import datetime
import csv
import nltk
import ssl
import streamlit as st
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from groq import Groq


GROQ_API_KEY = st.secrets["GROQ_API_KEY"]


ssl._create_default_https_context = ssl._create_unverified_context
nltk.data.path.append(os.path.abspath("nltk_data"))
nltk.download('punkt', quiet=True)

st.set_page_config(
    page_title="Healthbot",
    page_icon="🩺",
    layout="wide",
    initial_sidebar_state="expanded",
)

# CSS
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=DM+Serif+Display:ital@0;1&family=DM+Sans:wght@300;400;500;600&display=swap');

/* ── Global reset ── */
html, body, [class*="css"] {
    font-family: 'DM Sans', sans-serif;
}

/* ── Gradient background ── */
[data-testid="stAppViewContainer"] {
    background: linear-gradient(135deg, #0f1c2e 0%, #1a2d45 50%, #0d2137 100%);
    min-height: 100vh;
}

[data-testid="stHeader"] {
    background: transparent;
}

/* ── Sidebar ── */
[data-testid="stSidebar"] {
    background: linear-gradient(180deg, #0a1628 0%, #112240 100%);
    border-right: 1px solid rgba(100,180,255,0.12);
}
[data-testid="stSidebar"] * {
    color: #a8d4f5 !important;
}
[data-testid="stSidebar"] .stSelectbox label {
    color: #64b5f6 !important;
    font-weight: 600;
    letter-spacing: 0.05em;
    text-transform: uppercase;
    font-size: 0.75rem;
}

/* ── Sidebar selectbox ── */
[data-testid="stSidebar"] [data-baseweb="select"] > div {
    background: rgba(100,180,255,0.08) !important;
    border: 1px solid rgba(100,180,255,0.25) !important;
    border-radius: 10px !important;
    color: #e0f0ff !important;
}

/* ── Main title ── */
.hero-title {
    font-family: 'DM Serif Display', serif;
    font-size: 3.2rem;
    font-style: italic;
    background: linear-gradient(120deg, #64b5f6, #90caf9, #bbdefb);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
    background-clip: text;
    line-height: 1.1;
    margin-bottom: 0.2rem;
}
.hero-sub {
    color: #7eb8e8;
    font-size: 1.05rem;
    font-weight: 300;
    letter-spacing: 0.03em;
    margin-bottom: 2rem;
}

/* ── Cards ── */
.card {
    background: rgba(255,255,255,0.04);
    border: 1px solid rgba(100,180,255,0.15);
    border-radius: 16px;
    padding: 1.5rem 1.75rem;
    backdrop-filter: blur(10px);
    margin-bottom: 1.2rem;
}
.card-accent {
    border-left: 3px solid #42a5f5;
}

/* ── Chat bubbles ── */
.bubble-user {
    background: linear-gradient(135deg, #1565c0, #1976d2);
    color: #e3f2fd;
    border-radius: 18px 18px 4px 18px;
    padding: 0.75rem 1.1rem;
    margin: 0.5rem 0;
    font-size: 0.95rem;
    max-width: 80%;
    margin-left: auto;
    box-shadow: 0 4px 15px rgba(21,101,192,0.3);
}
.bubble-bot {
    background: rgba(255,255,255,0.06);
    border: 1px solid rgba(100,180,255,0.18);
    color: #ddeeff;
    border-radius: 18px 18px 18px 4px;
    padding: 0.75rem 1.1rem;
    margin: 0.5rem 0;
    font-size: 0.95rem;
    max-width: 80%;
    box-shadow: 0 4px 15px rgba(0,0,0,0.2);
    line-height: 1.6;
}
.bubble-label {
    font-size: 0.72rem;
    font-weight: 600;
    letter-spacing: 0.08em;
    text-transform: uppercase;
    margin-bottom: 0.25rem;
}
.label-user { color: #90caf9; text-align: right; }
.label-bot  { color: #4fc3f7; }

/* ── Input box ── */
[data-testid="stTextInput"] input {
    background: rgba(255,255,255,0.06) !important;
    border: 1px solid rgba(100,180,255,0.3) !important;
    border-radius: 12px !important;
    color: #e0f4ff !important;
    font-size: 1rem !important;
    padding: 0.75rem 1rem !important;
    transition: border-color 0.2s;
}
[data-testid="stTextInput"] input:focus {
    border-color: #42a5f5 !important;
    box-shadow: 0 0 0 3px rgba(66,165,245,0.15) !important;
}

/* ── Button ── */
.stButton > button {
    background: linear-gradient(135deg, #1565c0, #1976d2) !important;
    color: white !important;
    border: none !important;
    border-radius: 10px !important;
    padding: 0.55rem 1.4rem !important;
    font-weight: 600 !important;
    letter-spacing: 0.03em !important;
    transition: all 0.2s !important;
}
.stButton > button:hover {
    transform: translateY(-1px) !important;
    box-shadow: 0 6px 20px rgba(21,101,192,0.4) !important;
}

/* ── Divider ── */
hr { border-color: rgba(100,180,255,0.12) !important; }

/* ── Badges ── */
.badge {
    display: inline-block;
    background: rgba(66,165,245,0.15);
    border: 1px solid rgba(66,165,245,0.3);
    color: #90caf9;
    border-radius: 20px;
    padding: 0.2rem 0.7rem;
    font-size: 0.75rem;
    font-weight: 600;
    letter-spacing: 0.06em;
    margin-right: 0.4rem;
}

/* ── Disclaimer box ── */
.disclaimer {
    background: rgba(255,152,0,0.08);
    border: 1px solid rgba(255,152,0,0.25);
    border-radius: 12px;
    padding: 0.85rem 1.1rem;
    color: #ffcc80;
    font-size: 0.85rem;
    line-height: 1.5;
}

/* ── History row ── */
.history-row {
    background: rgba(255,255,255,0.03);
    border: 1px solid rgba(100,180,255,0.1);
    border-radius: 12px;
    padding: 1rem 1.2rem;
    margin-bottom: 0.8rem;
}
.history-ts {
    color: #546e7a;
    font-size: 0.75rem;
    margin-top: 0.4rem;
}
</style>
""", unsafe_allow_html=True)

#Load intents 
file_path = os.path.abspath("./intents_transformed.json")
with open(file_path, "r") as file:
    intents = json.load(file)

# Vectorizer & classifier
vectorizer = TfidfVectorizer(ngram_range=(1, 4))
clf = LogisticRegression(random_state=0, max_iter=10000)

tags, patterns, responses = [], [], {}
for intent in intents:
    tags.append(intent["tag"])
    patterns.append(intent["pattern"])
    responses[intent["pattern"]] = intent["response"]

x = vectorizer.fit_transform(patterns)
clf.fit(x, tags)

# Groq client
groq_client = Groq(api_key=GROQ_API_KEY)

GROQ_MODEL = "llama-3.3-70b-versatile"  

def stream_groq_response(user_query: str, raw_response: str):
    """Yield text chunks from Groq using stream=True — works with all Groq SDK versions."""
    system_prompt = (
        "You are Healthbot, a friendly and empathetic medical information assistant. "
        "You receive a user health query and a raw draft answer from an intent classifier. "
        "Rewrite it into a clear, warm, well-structured response — plain language, reassuring tone. "
        "Always recommend consulting a doctor for serious concerns. "
        "Keep it concise (2-4 sentences unless detail is needed). Never diagnose. "
        "Add a brief disclaimer if the topic is serious."
    )
    user_prompt = (
        f"User question: {user_query}\n\n"
        f"Raw draft answer: {raw_response}\n\n"
        "Please refine this into a polished, empathetic Healthbot response."
    )
    stream = groq_client.chat.completions.create(
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user",   "content": user_prompt},
        ],
        model=GROQ_MODEL,
        temperature=0.5,
        max_tokens=300,
        stream=True,      # ← standard streaming flag, works on all SDK versions
    )
    for chunk in stream:
        delta = chunk.choices[0].delta.content
        if delta:
            yield delta


def get_raw_response(input_text: str) -> str:
    """Return the raw intent-matched response (used as context for Groq streaming)."""
    normalized_input = input_text.strip().lower()
    transformed_text = vectorizer.transform([input_text])
    predicted_tag    = clf.predict(transformed_text)[0]

    for intent in intents:
        if intent["tag"] == predicted_tag:
            for pattern in patterns:
                if pattern.lower() == normalized_input:
                    return responses.get(pattern, "I found a related topic.")
            return "I found a related topic but couldn't match your exact phrasing."
    return "I'm not sure about that. Could you try rephrasing?"


counter = 0

# ── Sidebar ───────────────────────────────────
with st.sidebar:
    st.markdown("""
        <div style='text-align:center; padding: 1rem 0 1.5rem;'>
            <div style='font-size:2.8rem;'>🩺</div>
            <div style='font-family:"DM Serif Display",serif; font-size:1.4rem;
                        color:#90caf9; font-style:italic;'>Healthbot</div>
            <div style='color:#546e7a; font-size:0.78rem; margin-top:0.2rem;'>
                AI-powered health assistant
            </div>
        </div>
    """, unsafe_allow_html=True)

    menu = ["💬 Chat", "📜 History", "ℹ️ About"]
    choice = st.selectbox("Navigation", menu, label_visibility="collapsed")

    

# ── Pages ─────────────────────────────────────
if "💬 Chat" in choice:
    counter += 1

    col1, col2 = st.columns([2, 1])
    with col1:
        st.markdown('<div class="hero-title">Your Health,<br>Answered.</div>', unsafe_allow_html=True)
        st.markdown('<div class="hero-sub">Ask me about symptoms, conditions, or general wellness.</div>',
                    unsafe_allow_html=True)

    with col2:
        st.markdown("""
            <div class='card' style='text-align:center; margin-top:1rem;'>
                <div style='font-size:2.2rem;'>🌡️</div>
                <div style='color:#64b5f6; font-weight:600; margin-top:0.3rem;'>Ready to help</div>
                <div style='color:#546e7a; font-size:0.8rem;'>Refined by Groq AI</div>
            </div>
        """, unsafe_allow_html=True)

    # Suggestion chips
    st.markdown("""
        <div style='margin-bottom:1.2rem;'>
            <span class='badge'>🤒 Fever</span>
            <span class='badge'>😴 Sleep issues</span>
            <span class='badge'>🤕 Headache</span>
            <span class='badge'>💊 Medication</span>
            <span class='badge'>🫀 Heart health</span>
        </div>
    """, unsafe_allow_html=True)

    if not os.path.exists("chat_log.csv"):
        with open("chat_log.csv", "w", newline="", encoding="utf-8") as f:
            csv.writer(f).writerow(["User Input", "Chatbot Response", "Timestamp"])

    user_input = st.text_input(
        "Your question",
        placeholder="e.g. What are symptoms of diabetes?",
        key=f"user_input_{counter}",
        label_visibility="collapsed",
    )

    send_col, _ = st.columns([1, 5])
    with send_col:
        send = st.button("Send →", use_container_width=True)

    if user_input and send:
        # ── User bubble ──
        st.markdown(f"""
            <div class='bubble-label label-user'>You</div>
            <div class='bubble-user'>{user_input}</div>
            <div style='margin-top:0.8rem;'></div>
            <div class='bubble-label label-bot'>🩺 Healthbot</div>
        """, unsafe_allow_html=True)

        # ── Streaming bot response ──
        raw = get_raw_response(user_input)
        try:
            # st.write_stream consumes the generator and renders text word-by-word
            response = st.write_stream(stream_groq_response(user_input, raw))
        except Exception as e:
            response = raw
            st.markdown(f"<div class='bubble-bot'>{raw}<br><small style='color:#546e7a;'>_(Groq unavailable: {e})_</small></div>",
                        unsafe_allow_html=True)

        timestamp = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        with open("chat_log.csv", "a", newline="", encoding="utf-8") as f:
            csv.writer(f).writerow([user_input, response, timestamp])

        if str(response).strip().lower() in ["goodbye", "bye"]:
            st.success("Thanks for chatting! Take care. 👋")
            st.stop()

    # Disclaimer
    st.markdown("""
        <div class='disclaimer' style='margin-top:2rem;'>
            ⚠️ <b>Disclaimer:</b> Healthbot is for informational purposes only and does not constitute
            medical advice. Always consult a qualified healthcare professional for medical concerns.
        </div>
    """, unsafe_allow_html=True)


elif "📜 History" in choice:
    st.markdown('<div class="hero-title">Chat History</div>', unsafe_allow_html=True)
    st.markdown('<div class="hero-sub">Your previous conversations with Healthbot.</div>',
                unsafe_allow_html=True)

    if not os.path.exists("chat_log.csv"):
        st.info("No chat history yet. Start a conversation first!")
    else:
        with open("chat_log.csv", "r", encoding="utf-8") as f:
            rows = list(csv.reader(f))[1:]   # skip header

        if not rows:
            st.info("No messages yet.")
        else:
            for row in reversed(rows):
                st.markdown(f"""
                    <div class='history-row'>
                        <div style='color:#90caf9; font-size:0.78rem; font-weight:600;
                                    letter-spacing:0.06em; text-transform:uppercase;
                                    margin-bottom:0.3rem;'>You</div>
                        <div style='color:#e0f4ff;'>{row[0]}</div>
                        <div style='color:#4fc3f7; font-size:0.78rem; font-weight:600;
                                    letter-spacing:0.06em; text-transform:uppercase;
                                    margin: 0.6rem 0 0.3rem;'>🩺 Healthbot</div>
                        <div style='color:#b0d4ee; font-size:0.92rem;'>{row[1]}</div>
                        <div class='history-ts'>🕐 {row[2]}</div>
                    </div>
                """, unsafe_allow_html=True)


elif "ℹ️ About" in choice:
    st.markdown('<div class="hero-title">About Healthbot</div>', unsafe_allow_html=True)
    st.markdown('<div class="hero-sub">Built to make health information accessible.</div>',
                unsafe_allow_html=True)

    c1, c2, c3 = st.columns(3)
    for col, icon, title, desc in [
        (c1, "🔍", "Intent Engine",  "TF-IDF vectorisation + Logistic Regression classifies your query against a curated health intent library."),
        (c2, "🧠", "Groq AI Refiner","LLaMA3 running on Groq's ultra-fast inference rewrites raw answers into warm, readable responses."),
        (c3, "📜", "Chat History",   "Every conversation is saved locally so you can revisit past questions at any time."),
    ]:
        col.markdown(f"""
            <div class='card card-accent'>
                <div style='font-size:1.8rem;'>{icon}</div>
                <div style='color:#64b5f6; font-weight:600; margin:0.4rem 0 0.3rem;'>{title}</div>
                <div style='color:#7a9db8; font-size:0.88rem; line-height:1.5;'>{desc}</div>
            </div>
        """, unsafe_allow_html=True)

    st.markdown("""
        <div class='disclaimer' style='margin-top:1rem;'>
            ⚠️ <b>Disclaimer:</b> Healthbot is not a substitute for professional medical advice.
            If you have concerns about your health, please consult a doctor or qualified healthcare provider.
        </div>
    """, unsafe_allow_html=True)
