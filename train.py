import pandas as pd
import joblib

from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.multiclass import OneVsRestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.metrics import classification_report

# Load dataset
df = pd.read_csv("train.csv")

# Features
X = df["comment_text"]

# Targets
y = df[
    [
        "toxic",
        "severe_toxic",
        "obscene",
        "threat",
        "insult",
        "identity_hate"
    ]
]

# Train-test split
X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.2,
    random_state=42
)

# Pipeline
model = Pipeline([
    ("tfidf", TfidfVectorizer(max_features=10000)),
    ("clf", OneVsRestClassifier(LogisticRegression(max_iter=1000)))
])

# Train
model.fit(X_train, y_train)

# Evaluate
y_pred = model.predict(X_test)

print(classification_report(
    y_test["toxic"],
    y_pred[:,0]
))

# Save model
joblib.dump(model, "tox_model.pkl")

print("Model Saved Successfully!")