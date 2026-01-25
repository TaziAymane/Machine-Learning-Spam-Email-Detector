import os
import re
import joblib
from flask import Flask, request, jsonify, render_template

app = Flask(__name__)

# --- Load model files ---
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
VEC_PATH = os.path.join(BASE_DIR, "models", "tfidf_vectorizer.joblib")
MODEL_PATH = os.path.join(BASE_DIR, "models", "spam_model.joblib")

if not os.path.exists(VEC_PATH):
    raise FileNotFoundError(f"Vectorizer not found: {VEC_PATH}")
if not os.path.exists(MODEL_PATH):
    raise FileNotFoundError(f"Model not found: {MODEL_PATH}")

vectorizer = joblib.load(VEC_PATH)
model = joblib.load(MODEL_PATH)

def clean_text(s: str) -> str:
    s = s.lower()
    s = re.sub(r"http\S+|www\.\S+", " ", s)
    s = re.sub(r"\s+", " ", s).strip()
    return s

# --- Serve UI ---
@app.get("/")
def home():
    return render_template("index.html")

# --- Prediction API ---
@app.post("/predict")
def predict():
    data = request.get_json(silent=True) or {}
    text = (data.get("text") or "").strip()

    if not text:
        return jsonify({"error": "Text is required"}), 400

    x = vectorizer.transform([clean_text(text)])
    prob_spam = float(model.predict_proba(x)[0][1])
    label = "SPAM" if prob_spam >= 0.5 else "HAM"

    return jsonify({
        "label": label,
        "spam_probability": prob_spam
    })

if __name__ == "__main__":
    app.run(host="127.0.0.1", port=5000, debug=True)
