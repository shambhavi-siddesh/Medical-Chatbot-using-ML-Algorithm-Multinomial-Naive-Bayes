from flask import Flask, request, jsonify, render_template
from flask_cors import CORS
from classifier import load_model
from chatbot import extract_symptoms, predict_condition
from disease_info import disease_info

app = Flask(__name__)
CORS(app)

# Load ML model + vectorizer
model, vectorizer = load_model()

@app.route('/')
def home():
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    data = request.get_json()
    symptoms = extract_symptoms(data.get('symptom', ''))
    condition = predict_condition(symptoms, model, vectorizer)
    
    info = disease_info.get(condition, {})

    return jsonify({
        'predicted_condition': condition,
        'prevention': info.get('prevention'),
        'cure': info.get('cure')
    })

if __name__ == '__main__':
    app.run(debug=True)
