from flask import Flask, render_template, request, jsonify
import joblib
import pandas as pd
import numpy as np

app = Flask(__name__)

# Load the trained model
try:
    model = joblib.load('model/loan_model.pkl')
    label_encoders = joblib.load('model/label_encoders.pkl')
    feature_columns = joblib.load('model/feature_columns.pkl')
    print("Model loaded successfully!")
except:
    print("Error loading model. Please train the model first.")
    model = None

@app.route('/')
def home():
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    if model is None:
        return jsonify({'error': 'Model not loaded'})
    
    try:
        # Get form data
        data = request.json
        
        # Create input array
        input_data = {
            'business_revenue': int(data['revenue']),
            'business_age': int(data['business_age']),
            'business_sector': data['sector'],
            'lagos_region': data['region'],
            'loan_amount': int(data['loan_amount']),
            'interest_rate': float(data['interest_rate']),
            'loan_purpose': data['purpose'],
            'employees': int(data['employees']),
            'credit_history': int(data['credit_history'])
        }
        
        # Convert to DataFrame
        input_df = pd.DataFrame([input_data])
        
        # Encode categorical variables
        for col in ['business_sector', 'lagos_region', 'loan_purpose']:
            if col in label_encoders:
                input_df[col] = label_encoders[col].transform([input_data[col]])[0]
        
        # Ensure correct column order
        input_df = input_df[feature_columns]
        
        # Make prediction
        prediction = model.predict(input_df)[0]
        probability = model.predict_proba(input_df)[0][1]
        
        # Return result
        result = {
            'prediction': 'HIGH RISK (Likely Default)' if prediction == 1 else 'LOW RISK (Likely Repay)',
            'probability': f"{probability:.2%}",
            'risk_level': 'high' if prediction == 1 else 'low'
        }
        
        return jsonify(result)
    
    except Exception as e:
        return jsonify({'error': str(e)})

if __name__ == '__main__':
    app.run(debug=True, host='0.0.0.0', port=8000)