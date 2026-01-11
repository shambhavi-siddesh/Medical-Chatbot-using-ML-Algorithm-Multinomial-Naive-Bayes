from classifier import load_model
import re

# Load model & vectorizer once
model, vectorizer = load_model()

def extract_symptoms(user_input: str):
    user_input = user_input.lower()
    user_input = re.sub(r'[^\w\s]', '', user_input)
    return user_input

def predict_condition(symptoms, model, vectorizer):
    # Convert text to vector
    symptoms_vector = vectorizer.transform([symptoms])

    # Predict condition
    prediction = model.predict(symptoms_vector)[0]

    return prediction
