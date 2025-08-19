import pandas as pd
import numpy as np
from sklearn.preprocessing import LabelEncoder, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer

def preprocess_data(df):
    # Handle missing values in 'TotalCharges'
    # Convert ' ' to NaN and then to numeric
    df['total_charges'] = pd.to_numeric(df['total_charges'], errors='coerce')
    
    # Impute missing TotalCharges with the mean
    imputer = SimpleImputer(strategy='mean')
    df['total_charges'] = imputer.fit_transform(df[['total_charges']])

    # Drop customerID as it is not needed for modeling
    df = df.drop(columns=['customer_id'])

    # Convert 'No internet service' and 'No phone service' to 'No' for consistency
    for col in ['multiple_lines', 'online_security', 'online_backup', 'device_protection', 'tech_support', 'streaming_tv', 'streaming_movies']:
        df[col] = df[col].replace({'No internet service': 'No', 'No phone service': 'No'})

    # Convert 'Yes'/'No' columns to 1/0
    binary_cols = ['partner', 'dependents', 'phone_service', 'paperless_billing', 'online_security', 'online_backup', 'device_protection', 'tech_support', 'streaming_tv', 'streaming_movies', 'churn']
    for col in binary_cols:
        df[col] = df[col].map({'Yes': 1, 'No': 0})

    # Convert 'gender' to numerical (Male: 1, Female: 0)
    df['gender'] = df['gender'].map({'Male': 1, 'Female': 0})

    # One-hot encode categorical features
    categorical_cols = ['multiple_lines', 'internet_service', 'contract', 'payment_method']
    
    # Create a ColumnTransformer for one-hot encoding
    preprocessor = ColumnTransformer(
        transformers=[
            ('cat', OneHotEncoder(handle_unknown='ignore'), categorical_cols)
        ], 
        remainder='passthrough'
    )

    # Fit and transform the data
    X = df.drop(columns=['churn'])
    y = df['churn']

    X_processed = preprocessor.fit_transform(X)

    # Get feature names after one-hot encoding
    onehot_feature_names = preprocessor.named_transformers_['cat'].get_feature_names_out(categorical_cols)
    remaining_feature_names = [col for col in X.columns if col not in categorical_cols]
    
    # Combine all feature names
    all_feature_names = list(onehot_feature_names) + remaining_feature_names

    # Convert the processed data back to a DataFrame
    X_processed_df = pd.DataFrame(X_processed, columns=all_feature_names)

    return X_processed_df, y

if __name__ == "__main__":
    try:
        df = pd.read_csv('customer_churn_data.csv')
        X_processed, y = preprocess_data(df)
        print("Data preprocessing complete. Processed features shape:", X_processed.shape)
        print("Target variable shape:", y.shape)
        # You can save the processed data if needed
        # X_processed.to_csv('processed_features.csv', index=False)
        # y.to_csv('processed_target.csv', index=False)
    except FileNotFoundError:
        print("Error: customer_churn_data.csv not found. Please run generate_data.py first.")
    except Exception as e:
        print(f"An error occurred during preprocessing: {e}")