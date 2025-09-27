import pandas as pd
import numpy as np

def transform_to_lagos_data():
    # 1. Load your original dataset
    df = pd.read_csv('data/credit_risk_dataset.csv')
    
    # 2. Fix the age outlier (144 years old)
    df['person_age'] = df['person_age'].apply(lambda x: min(x, 65))
    
    # 3. Transform to Lagos business data
    np.random.seed(42)
    
    # Business revenue (scale up personal income)
    df['business_revenue'] = (df['person_income'] * np.random.uniform(1.5, 3.0, len(df))).astype(int)
    
    # Business age
    df['business_age'] = np.where(df['person_emp_length'] > 10, 10, df['person_emp_length'])
    df['business_age'] = df['business_age'].fillna(3).astype(int)
    
    # Lagos regions
    lagos_regions = ['Lagos Island', 'Lagos Mainland', 'Ikeja', 'Victoria Island', 'Surulere']
    df['lagos_region'] = np.random.choice(lagos_regions, len(df))
    
    # Nigerian business sectors
    sectors = ['Retail Trade', 'Food Business', 'Fashion', 'Tech Services', 'Transport']
    df['business_sector'] = np.random.choice(sectors, len(df))
    
    # Loan purpose mapping
    purpose_map = {
        'PERSONAL': 'Working Capital',
        'EDUCATION': 'Business Expansion', 
        'MEDICAL': 'Equipment Purchase',
        'VENTURE': 'Startup Funding',
        'HOMEIMPROVEMENT': 'Premises Upgrade',
        'DEBTCONSOLIDATION': 'Debt Restructuring'
    }
    df['loan_purpose'] = df['loan_intent'].map(purpose_map)
    
    # Number of employees
    df['employees'] = np.random.randint(1, 15, len(df))
    
    # Keep target variable
    df.rename(columns={'loan_status': 'will_default'}, inplace=True)
    
    # Select final columns
    final_columns = [
        'business_revenue', 'business_age', 'business_sector', 'lagos_region',
        'loan_amnt', 'loan_int_rate', 'loan_purpose', 'employees', 
        'cb_person_cred_hist_length', 'will_default'
    ]
    
    df_final = df[final_columns].copy()
    df_final.columns = [col.replace('loan_amnt', 'loan_amount')
                       .replace('loan_int_rate', 'interest_rate')
                       .replace('cb_person_cred_hist_length', 'credit_history') for col in df_final.columns]
    
    # Handle missing values
    df_final['interest_rate'] = df_final['interest_rate'].fillna(df_final['interest_rate'].median())
    
    print("Data transformation complete!")
    print(f"Final dataset shape: {df_final.shape}")
    
    return df_final

# Run the transformation
if __name__ == "__main__":
    lagos_data = transform_to_lagos_data()
    lagos_data.to_csv('data/lagos_business_loans.csv', index=False)
    print("Saved as 'data/lagos_business_loans.csv'")