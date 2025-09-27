**Lagos SME Loan Risk Prediction**

A machine learning–powered web application for predicting the risk of default on loans taken by small and medium enterprises (SMEs) in Lagos.
The system includes data transformation, model training, and a Flask-based API/web interface for real-time predictions.

**🚀 Features**

Data Transformation: Converts a raw credit dataset into a Lagos-specific SME loan dataset (transform_data.py).

Model Training: Trains a Random Forest classifier to predict loan default risk (train_model.py).

Web Application: Flask app (app.py) that serves a prediction API and front-end interface.

Categorical Encoding: Automatically handles categorical features like sector, region, and loan purpose.

Probability Output: Provides both prediction (High/Low Risk) and probability of default.

📂 Repository Structure
├── app.py                  # Flask web application for predictions
├── train_model.py          # Script to train and save the ML model
├── transform_data.py       # Data transformation pipeline
├── model/                  # Saved model and encoders
│   ├── loan_model.pkl
│   ├── label_encoders.pkl
│   └── feature_columns.pkl
├── data/                   # Raw and transformed datasets
│   ├── credit_risk_dataset.csv
│   └── lagos_business_loans.csv
├── Untitled.ipynb          # Notebook for experimentation
└── templates/              # HTML templates (index.html, etc.)

**⚙️ Installation**

Clone the repository:

git clone https://github.com/your-username/lagos-loan-risk-prediction.git
cd lagos-loan-risk-prediction


Create and activate a virtual environment:

python -m venv venv
source venv/bin/activate   # Mac/Linux
venv\Scripts\activate      # Windows


Install dependencies:

pip install -r requirements.txt

**▶️ Usage**
1. Transform Raw Data

Convert the raw credit_risk_dataset.csv into a Lagos-specific SME dataset:

python transform_data.py

2. Train the Model

Train and save the Random Forest loan risk model:

python train_model.py

3. Run the Flask App

Start the prediction API:

python app.py


Visit the app in your browser at:

http://127.0.0.1:8000

**📊 Example API Request**

POST request to /predict with JSON body:

{
  "revenue": 500000,
  "business_age": 5,
  "sector": "Retail Trade",
  "region": "Ikeja",
  "loan_amount": 200000,
  "interest_rate": 12.5,
  "purpose": "Business Expansion",
  "employees": 8,
  "credit_history": 6
}


Response:

{
  "prediction": "LOW RISK (Likely Repay)",
  "probability": "8.75%",
  "risk_level": "low"
}

**🧠 Model Details**

Algorithm: Random Forest Classifier

Features: Business revenue, age, sector, location, loan amount, interest rate, purpose, employees, credit history

Target: Loan default risk (will_default)

Training Accuracy: Printed after training (e.g., ~85%)

**🛠️ Tech Stack**

Backend: Flask

Machine Learning: scikit-learn (Random Forest)

Data Handling: pandas, NumPy

Serialization: joblib

**🤝 Contributing**

Contributions are welcome!
Open an issue or submit a pull request to suggest improvements.

**📜 License**

This project is licensed under the MIT License.
