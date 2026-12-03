"""
Build and save the model.
LOAD -> CLEAN -> BUILD -> SAVE

Run:  python train.py
"""
import json
import os
import pickle
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import cross_val_score
from sklearn.pipeline import Pipeline
from preprocess import clean_text

INTENTS_FILE = "data/intents.json"
MODEL_FILE = "model/chatbot_model.pkl"

def load_training_data():
    """Return two lists: sentences (X) and their intent labels (y)."""
    with open(INTENTS_FILE, encoding="utf-8") as f:
        intents = json.load(f)["intents"]

    sentences, labels = [], []
    for intent in intents:
        for pattern in intent["patterns"]:
            sentences.append(clean_text(pattern))
            labels.append(intent["tag"])
    return sentences, labels

def build_model():
    """TF-IDF turns each sentence into a vector of scores.
    Logistic Regression learns which scores point to which intent.
    """
    return Pipeline([
        ("tfidf", TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 4))),
        ("classifier", LogisticRegression(C=10, max_iter=1000)),
    ])

def main():
    sentences, labels = load_training_data()
    print(f"Loaded {len(sentences)} example sentences for {len(set(labels))} intents.")

    model = build_model()

    scores = cross_val_score(model, sentences, labels, cv = 5)
    print(f"Cross-validation accuracy: {scores.mean():.0%}")

    model.fit(sentences, labels)

    os.makedirs("model", exist_ok = True)
    with open(MODEL_FILE, "wb") as f:
        pickle.dump(model, f)
    print(f"Model saved to {MODEL_FILE}")

if __name__ == "__main__":
    main()