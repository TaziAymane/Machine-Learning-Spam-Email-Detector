import os
import re
import joblib
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, confusion_matrix

# ------------------- 1) Load Data ---------------
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_PATH = os.path.join(BASE_DIR, '..', 'data', 'spam_ham_dataset.csv')
LABEL_COL = "label"
TEXT_COL = "text"

df = pd.read_csv(DATA_PATH)
# print(df.head())

# Basic sanity check
if LABEL_COL not in df.columns or TEXT_COL not in df.columns:
    raise ValueError(
        f"Expected columns {LABEL_COL} and {TEXT_COL} ."
        f"Found : {list(df.columns)}. Update LABEL_COL/TEXT_COL in the script." 
    )
# else :
#     print('your variabls is good ')
df = df[[LABEL_COL, TEXT_COL]].dropna()

# ---------- 2) Clean text ----------
def clean_text(s: str) -> str:
    s = s.lower()
    s = re.sub(r"http\S+|www\.\S+", " ", s) # remove URLs
    s = re.sub(r"\s+", " ", s).strip() # normalize spaces
    return s
df["clean_text"] = df[TEXT_COL].astype(str).apply(clean_text)

# ---------- 3) Encode labels ----------
# map ham->0, spam->1
df['y'] = df[LABEL_COL].astype(str).str.lower().map({"ham": 0, "spam": 1})

if df['y'].isna().any():
    bad = df[df["y"].isna()][LABEL_COL].unique()
    raise ValueError(f"Unknow label values found: {bad}.Expected only 'ham' or 'spam' .")


# ---------- 4) Train/test split ----------
X_train, X_test, y_train, y_test = train_test_split(
    df['clean_text'],
    df['y'],
    test_size=0.2,
    random_state=42,
    stratify = df['y'],
)

# ---------- 5) Vectorize (TF-IDF) ----------
vectorizer = TfidfVectorizer(
    ngram_range=(1, 2),
    min_df=2,
    max_df=0.95,
)

X_train_vec = vectorizer.fit_transform(X_train)
X_test_vec = vectorizer.transform(X_test)

# ---------- 6) Train model ----------
model = LogisticRegression(max_iter=2000)
model.fit(X_train_vec, y_train)

# ---------- 7) Evaluate ----------
pred = model.predict(X_test_vec)
print("\n====Confusion MAtrix ====")
print(confusion_matrix(y_test, pred))

print('\n===== Classification Report ====')
print(classification_report(y_test, pred, target_names=["ham", "spam"]))


# ---------- 8) Save artifacts ----------
os.makedirs('models', exist_ok=True)
joblib.dump(vectorizer, "models/tfidf_vectrorizer.joblib")
joblib.dump(model, "models/spam_model.joblib")

print("\nSaved:")
print("- models/tfidf_vectorizer.joblib")
print("- models/spam_model.joblib")
