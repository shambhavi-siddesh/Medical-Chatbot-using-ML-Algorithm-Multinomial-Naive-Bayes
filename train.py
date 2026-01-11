import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
import joblib
import os

def train_model():
    data_path = 'data/medical_dataset.csv'
    if not os.path.exists(data_path):
        print(f"[ERROR] File not found: {data_path}")
        return

    data = pd.read_csv(data_path)

    # Check for required columns
    if 'symptom' not in data.columns or 'condition' not in data.columns:
        print(f"[ERROR] The CSV file must contain 'symptom' and 'condition' columns.")
        print(f"Found columns: {data.columns.tolist()}")
        return

    X = data['symptom']
    y = data['condition']

    # Vectorization
    vectorizer = TfidfVectorizer()
    X_vectorized = vectorizer.fit_transform(X)

    # Model training
    model = MultinomialNB()
    model.fit(X_vectorized, y)

    # Save model and vectorizer
    os.makedirs('app/model', exist_ok=True)
    joblib.dump(model, 'app/model/medical_model.pkl')
    joblib.dump(vectorizer, 'app/model/vectorizer.pkl')

    print("[INFO] Model and vectorizer saved successfully in 'app/model/'")

if __name__ == '__main__':
    train_model()
