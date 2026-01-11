from classifier import load_model
from chatbot import extract_symptoms, predict_condition

# Updated prevention and cure info for diseases
disease_info = {
    "Migraine": {
        "prevention": "Avoid triggers like stress, bright lights, certain foods; maintain regular sleep and hydration.",
        "cure": "Pain relief medications, rest, and preventive medications as prescribed by a doctor."
    },
    "Flu": {
        "prevention": "Get flu vaccine, wash hands often, avoid close contact with sick people.",
        "cure": "Rest, fluids, and antiviral drugs if prescribed."
    },
    "Heart Disease": {
        "prevention": "Maintain a healthy diet, exercise regularly, avoid smoking, and manage stress.",
        "cure": "Medications, lifestyle changes, and surgery if needed."
    },
    "Allergy": {
        "prevention": "Avoid allergens, use air filters, and keep windows closed during high pollen seasons.",
        "cure": "Antihistamines, decongestants, and allergy shots."
    },
    "Gingivitis": {
        "prevention": "Practice good oral hygiene and visit your dentist regularly.",
        "cure": "Professional cleaning and improved oral care."
    },
    "Conjunctivitis": {
        "prevention": "Avoid touching your eyes and wash hands frequently.",
        "cure": "Use eye drops and antibiotics if bacterial."
    },
    "Food Poisoning": {
        "prevention": "Handle food properly, cook thoroughly, and wash hands.",
        "cure": "Stay hydrated, rest, and antibiotics if necessary."
    },
    "Oral Infection": {
        "prevention": "Maintain good oral hygiene and avoid tobacco.",
        "cure": "Antibiotics and dental treatment."
    },
    "Tonsillitis": {
        "prevention": "Avoid close contact with infected individuals and maintain good hygiene.",
        "cure": "Rest, antibiotics if bacterial, and tonsillectomy in severe cases."
    },
    "Sinusitis": {
        "prevention": "Avoid upper respiratory infections and manage allergies.",
        "cure": "Decongestants, nasal sprays, and antibiotics if bacterial."
    },
    "Sciatica": {
        "prevention": "Use proper lifting techniques and exercise to strengthen your back.",
        "cure": "Physical therapy, pain medications, and surgery if severe."
    },
    "Urinary Tract Infection": {
        "prevention": "Stay hydrated and maintain proper hygiene.",
        "cure": "Antibiotics."
    },
    "Measles": {
        "prevention": "Get the MMR vaccination.",
        "cure": "Supportive care, rest, and fluids."
    },
    "Lupus": {
        "prevention": "No known prevention; avoid triggers such as sunlight and stress.",
        "cure": "Immunosuppressants and anti-inflammatory drugs."
    },
    "Irritable Bowel Syndrome": {
        "prevention": "Manage stress and avoid trigger foods.",
        "cure": "Diet changes, medications, and stress management."
    },
    "Tuberculosis": {
        "prevention": "Get the BCG vaccine and avoid exposure to infected individuals.",
        "cure": "Long-term antibiotic treatment."
    },
    "Hepatitis": {
        "prevention": "Vaccination and avoid contaminated food and needles.",
        "cure": "Antiviral medications and supportive care."
    },
    "Diabetes": {
        "prevention": "Maintain a healthy diet, exercise regularly, and keep a healthy weight.",
        "cure": "Insulin therapy, medications, and lifestyle changes."
    },
    "Depression": {
        "prevention": "Practice stress management and seek social support.",
        "cure": "Therapy, medications, and lifestyle changes."
    },
    "Anxiety Disorder": {
        "prevention": "Use stress reduction techniques and exercise regularly.",
        "cure": "Therapy and medications."
    },
    "COVID-19": {
        "prevention": "Wear masks, practice social distancing, get vaccinated, and wash hands frequently.",
        "cure": "Supportive care, hospitalization if severe, and antiviral medications under doctor supervision."
    }
}

def main():
    print("Medical Chatbot (type 'exit' to quit)")
    model, vectorizer = load_model()
    while True:
        user_input = input("\nEnter your symptoms: ")
        if user_input.lower() in ('exit', 'quit'):
            print("Goodbye!")
            break
        symptoms = extract_symptoms(user_input)
        condition = predict_condition(symptoms)
        print(f"Predicted condition: {condition}")

        # Print prevention and cure info if available
        info = disease_info.get(condition)
        if info:
            print(f"Prevention: {info['prevention']}")
            print(f"Cure: {info['cure']}")
        else:
            print("Prevention and cure information not available for this condition.")

if __name__ == "__main__":
    main()
