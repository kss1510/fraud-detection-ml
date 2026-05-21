from flask import Flask, request, jsonify, render_template
import joblib
import numpy as np

app = Flask(__name__)

# Load model + scaler + features
model = joblib.load('../model/model.pkl')
scaler = joblib.load('../model/scaler.pkl')
features = joblib.load('../model/features.pkl')  # ['V14', ..., 'V9']

@app.route('/')
def home():
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    data = request.json['features']

    data = np.array(data).reshape(1, -1)
    data = scaler.transform(data)

    prediction = model.predict(data)[0]
    prob = model.predict_proba(data)[0][1]

    return jsonify({
        'Fraud': int(prediction),
        'Confidence': round(float(prob)*100, 2)
    })

if __name__ == '__main__':
    app.run(debug=True)