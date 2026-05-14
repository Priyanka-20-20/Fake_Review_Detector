from flask import Flask, request, jsonify
from flask_cors import CORS
import pickle
import re

app = Flask(__name__)
CORS(app)

# ---------------------------
# Load model & vectorizer
# ---------------------------
model = pickle.load(open('../model/model.pkl', 'rb'))
vectorizer = pickle.load(open('../model/vectorizer.pkl', 'rb'))

# ---------------------------
# Clean text
# ---------------------------
def clean_text(text):
    text = str(text).lower()
    text = re.sub(r'[^a-zA-Z ]', '', text)
    return text

# ---------------------------
# Prediction API
# ---------------------------
@app.route('/predict', methods=['POST'])
def predict():
    data = request.get_json()
    review = data['review']

    # Clean
    review = clean_text(review)

    # Vectorize
    review_vector = vectorizer.transform([review])

    # Predict
    prediction = model.predict(review_vector)[0]

    # ---------------------------
    # FINAL FIX (IMPORTANT)
    # ---------------------------
    if prediction == 0:
        result = "Real Review ✅"
    else:
        result = "Fake Review ❌"

    return jsonify({'prediction': result})

# ---------------------------
# Run server
# ---------------------------
if __name__ == '__main__':
    app.run(debug=True)