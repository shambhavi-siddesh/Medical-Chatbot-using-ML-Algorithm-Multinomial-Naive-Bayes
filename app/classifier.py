import os
import pandas as pd
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.naive_bayes import MultinomialNB
import joblib

BASE_DIR = os.path.dirname(os.path.abspath(__file__))   # app/
MODEL_DIR = os.path.join(BASE_DIR, "model")             # app/model
DATA_PATH = os.path.join(BASE_DIR, "..", "data", "medical_dataset.csv")  # ../data/medical_dataset.csv

def train_model():
    # Load dataset
    data = pd.read_csv(DATA_PATH)

    X = data['symptom']
    y = data['condition']

    # Vectorize symptoms
    vectorizer = CountVectorizer()
    X_vectorized = vectorizer.fit_transform(X)

    # Train model
    model = MultinomialNB()
    model.fit(X_vectorized, y)

    # Saving paths
    model_path = os.path.join(MODEL_DIR, "medical_model.pkl")
    vectorizer_path = os.path.join(MODEL_DIR, "vectorizer.pkl")

    # Save files
    joblib.dump(model, model_path)
    joblib.dump(vectorizer, vectorizer_path)

    print(f"[INFO] Model saved to {model_path}")
    print(f"[INFO] Vectorizer saved to {vectorizer_path}")

    return model, vectorizer


def load_model():
    model_path = os.path.join(MODEL_DIR, "medical_model.pkl")
    vectorizer_path = os.path.join(MODEL_DIR, "vectorizer.pkl")

    model = joblib.load(model_path)
    vectorizer = joblib.load(vectorizer_path)

    return model, vectorizer
