import os
import re
import joblib

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
VEC_PATH = os.path.join(BASE_DIR, "models", "tfidf_vectorizer.joblib")
MODEL_PATH = os.path.join(BASE_DIR, "models", "spam_model.joblib")

def clean_text(s: str) -> str:
    s = s.lower()
    s = re.sub(r"http\S+|www\.\S+", " ", s)
    s = re.sub(r"\s+", " ", s).strip()
    return s

"""
print("VEC_PATH =", VEC_PATH)
print("Exists?  =", os.path.exists(VEC_PATH))
print("MODEL_PATH=", MODEL_PATH)
print("Exists?  =", os.path.exists(MODEL_PATH))
"""
vectorizer = joblib.load(VEC_PATH)
model = joblib.load(MODEL_PATH)


while True:
    text = input('\nPaste email/text (or type "quit"): ').strip()
    if text.lower() == "quit":
        break

    x = vectorizer.transform([clean_text(text)])
    prob_spam = model.predict_proba(x)[0][1]
    label = "SPAM" if prob_spam >= 0.5 else "HAM"

    print(f"Prediction: {label} | spam probability = {prob_spam:.3f}")
