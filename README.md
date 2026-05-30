# Healthbot 🩺

Healthbot is an AI-powered healthcare information assistant built with Streamlit. It combines traditional machine learning (TF-IDF + Logistic Regression) with the Groq LLM API to provide fast, user-friendly, and conversational responses to health-related questions. 

---

## Features

* 🤖 AI-powered health information assistant
* 🧠 Intent classification using TF-IDF and Logistic Regression
* ⚡ Fast response generation using Groq LLaMA models
* 💬 Real-time streaming responses
* 📜 Chat history storage and viewing
* 🎨 Modern healthcare-themed Streamlit UI
* 🔍 Supports symptom and wellness-related queries
* 📱 Responsive dashboard design

---

## Tech Stack

* Python
* Streamlit
* Scikit-learn
* NLTK
* Groq API
* TF-IDF Vectorizer
* Logistic Regression
* HTML/CSS Styling

---

## Project Structure

```text
Healthbot/
│
├── app.py
├── intents_transformed.json
├── chat_log.csv
├── requirements.txt
├── nltk_data/
└── README.md
```

---

## Installation

### 1. Clone the repository

```bash
git clone https://github.com/your-username/healthbot.git

cd healthbot
```

### 2. Create a virtual environment

```bash
python -m venv venv
```

### Windows

```bash
venv\Scripts\activate
```

### Linux / Mac

```bash
source venv/bin/activate
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

---

## Configure Groq API Key

Create a `.streamlit/secrets.toml` file:

```toml
GROQ_API_KEY = "your_groq_api_key_here"
```

The application reads the key using:

```python
GROQ_API_KEY = st.secrets["GROQ_API_KEY"]
```



---

## Running the Application

```bash
streamlit run app.py
```

The application will open in your browser at:

```text
http://localhost:8501
```

---

## How It Works

### Intent Classification

The system uses:

```text
TF-IDF Vectorizer
        ↓
Logistic Regression
        ↓
Intent Prediction
```

The predicted intent is matched against predefined responses stored in:

```text
intents_transformed.json
```



---

### Response Enhancement

The raw intent response is sent to the Groq API where a LLaMA model rewrites it into a more natural and empathetic answer.

Current model:

```text
llama-3.3-70b-versatile
```



---

## Application Pages

### 💬 Chat

* Ask health-related questions
* Receive AI-enhanced responses
* Real-time streaming output
* Automatic chat logging

### 📜 History

* View previous conversations
* Stored locally in:

```text
chat_log.csv
```

### ℹ️ About

* Project overview
* Architecture explanation
* Feature information

---

## Example Questions

```text
What are the symptoms of diabetes?

How can I reduce stress?

What causes headaches?

What are common signs of fever?

How much sleep should an adult get?
```

---

## Safety Notice

Healthbot is designed for educational and informational purposes only.

It does not:

* Diagnose diseases
* Prescribe medications
* Replace professional medical advice
* Handle medical emergencies

Always consult a qualified healthcare professional for medical concerns.

---

## Future Improvements

* Voice-based interaction
* Multilingual support
* RAG-based medical knowledge retrieval
* User authentication
* Database-backed chat history
* Medical document analysis
* Appointment recommendation system

---

## Author

Developed as an AI-powered healthcare assistant project using Streamlit, Machine Learning, and Groq LLM integration. 

---

## License

This project is intended for educational and research purposes. Use responsibly and verify medical information with qualified healthcare professionals.
