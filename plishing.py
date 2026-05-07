import os
import re
import sys
import subprocess
import importlib

required_packages = [
    "pandas",
    "numpy",
    "scikit-learn",
    "matplotlib",
    "seaborn"
]

for package in required_packages:
    try:
        importlib.import_module(package)
    except ImportError:
        print(f"Installing missing package: {package}")
        subprocess.check_call([sys.executable, "-m", "pip", "install", package])

import pandas as pd
import numpy as np

from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    classification_report
)

import matplotlib.pyplot as plt
import seaborn as sns

# ---------------------------------------------------
# LOAD DATASET
# ---------------------------------------------------

def load_dataset(filename="emails.csv"):
    if os.path.exists(filename):
        data = pd.read_csv(filename)
    else:
        print(f"Warning: '{filename}' not found. Using sample dataset instead.")
        data = pd.DataFrame({
            "text": [
                "Your account has been suspended. Click http://fakebank.example.com to verify.",
                "Reminder: Your package delivery is delayed. Visit http://tracking.example.com.",
                "Hi team, please find the attached report for this quarter.",
                "Dear user, your invoice is ready. Review it now.",
                "Can we reschedule our meeting to Thursday at 2pm?"
            ],
            "label": ["phishing", "phishing", "safe", "phishing", "safe"]
        })
    return data


data = load_dataset("emails.csv")

print("\nDataset Preview:\n")
print(data.head())

# ---------------------------------------------------
# FEATURE ENGINEERING
# ---------------------------------------------------

# Function to clean text
def clean_text(text):

    text = text.lower()

    # Remove URLs
    text = re.sub(r"http\S+", "", text)

    # Remove special characters
    text = re.sub(r"[^a-zA-Z ]", "", text)

    return text


data["clean_text"] = data["text"].apply(clean_text)

# ---------------------------------------------------
# EXTRACT FEATURES
# ---------------------------------------------------

vectorizer = TfidfVectorizer(
    stop_words='english',
    max_features=3000
)

X = vectorizer.fit_transform(data["clean_text"])

# Labels
y = data["label"]

# ---------------------------------------------------
# SPLIT DATA
# ---------------------------------------------------

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

# ---------------------------------------------------
# TRAIN MODEL
# ---------------------------------------------------

model = LogisticRegression(max_iter=1000)

model.fit(X_train, y_train)

# ---------------------------------------------------
# PREDICTIONS
# ---------------------------------------------------

y_pred = model.predict(X_test)

# ---------------------------------------------------
# EVALUATION
# ---------------------------------------------------

accuracy = accuracy_score(y_test, y_pred)

print("\nModel Accuracy:")
print(f"{accuracy * 100:.2f}%")

print("\nClassification Report:\n")
print(classification_report(y_test, y_pred))

# ---------------------------------------------------
# CONFUSION MATRIX
# ---------------------------------------------------

cm = confusion_matrix(y_test, y_pred)

print("\nConfusion Matrix:\n")
print(cm)

# Plot confusion matrix
plt.figure(figsize=(6, 4))

sns.heatmap(
    cm,
    annot=True,
    fmt='d',
    cmap='Blues',
    xticklabels=["Phishing", "Safe"],
    yticklabels=["Phishing", "Safe"]
)

plt.title("Confusion Matrix")
plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.tight_layout()

output_image = "confusion_matrix.png"
plt.savefig(output_image)
print(f"Confusion matrix saved as {output_image}")

# ---------------------------------------------------
# TEST CUSTOM EMAIL
# ---------------------------------------------------

while True:

    print("\n-----------------------------------")
    user_email = input("Enter email text (or type quit): ")

    if user_email.lower() == "quit":
        break

    cleaned = clean_text(user_email)

    vector = vectorizer.transform([cleaned])

    prediction = model.predict(vector)[0]

    probability = model.predict_proba(vector)

    print("\nPrediction:", prediction.upper())

    print("Confidence:", np.max(probability) * 100, "%")