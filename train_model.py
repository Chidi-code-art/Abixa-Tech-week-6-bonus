import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score
import joblib

def train_loan_model():
    # 1. Load transformed data
    df = pd.read_csv('data/lagos_business_loans.csv')
    
    # 2. Prepare features (convert text to numbers)
    from sklearn.preprocessing import LabelEncoder
    
    # Encode categorical variables
    label_encoders = {}
    categorical_cols = ['business_sector', 'lagos_region', 'loan_purpose']
    
    for col in categorical_cols:
        le = LabelEncoder()
        df[col] = le.fit_transform(df[col])
        label_encoders[col] = le
    
    # 3. Split data into features (X) and target (y)
    X = df.drop('will_default', axis=1)
    y = df['will_default']
    
    # 4. Split into training and testing sets
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    
    # 5. Train Random Forest model
    model = RandomForestClassifier(n_estimators=100, random_state=42)
    model.fit(X_train, y_train)
    
    # 6. Check accuracy
    y_pred = model.predict(X_test)
    accuracy = accuracy_score(y_test, y_pred)
    print(f"Model trained with {accuracy:.2%} accuracy")
    
    # 7. Save model and encoders
    joblib.dump(model, 'model/loan_model.pkl')
    joblib.dump(label_encoders, 'model/label_encoders.pkl')
    joblib.dump(X.columns.tolist(), 'model/feature_columns.pkl')
    
    print("Model saved successfully!")
    return model, label_encoders

if __name__ == "__main__":
    train_loan_model()