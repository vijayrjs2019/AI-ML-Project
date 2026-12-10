"""Re-creates the notebook pipeline and saves the model for the API.

Usage:  python train.py            (expects train.txt in this folder)
"""
import joblib
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split

from preprocess import clean_text

df = pd.read_csv("train.txt", sep=";", header=None, names=["text", "emotion"])

# Same label numbering as the notebook (order of first appearance)
emotion_numbers = {emo: i for i, emo in enumerate(df["emotion"].unique())}
labels = {i: emo for emo, i in emotion_numbers.items()}
df["emotion"] = df["emotion"].map(emotion_numbers)
df["text"] = df["text"].apply(clean_text)

X_train, X_test, y_train, y_test = train_test_split(
    df["text"], df["emotion"], test_size=0.20, random_state=42
)

vectorizer = TfidfVectorizer()
X_train_t = vectorizer.fit_transform(X_train)
X_test_t = vectorizer.transform(X_test)

model = LogisticRegression(max_iter=1000)
model.fit(X_train_t, y_train)
print("Test accuracy:", accuracy_score(y_test, model.predict(X_test_t)))

joblib.dump({"vectorizer": vectorizer, "model": model, "labels": labels}, "model.joblib")
print("Saved model.joblib with labels:", labels)
