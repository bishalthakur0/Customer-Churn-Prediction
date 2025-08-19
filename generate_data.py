import pandas as pd
import numpy as np

def generate_customer_data(num_customers=1000):
    np.random.seed(42)

    data = {
        'customer_id': range(1, num_customers + 1),
        'gender': np.random.choice(['Male', 'Female'], num_customers),
        'senior_citizen': np.random.choice([0, 1], num_customers, p=[0.8, 0.2]),
        'partner': np.random.choice(['Yes', 'No'], num_customers),
        'dependents': np.random.choice(['Yes', 'No'], num_customers),
        'tenure': np.random.randint(1, 73, num_customers),
        'phone_service': np.random.choice(['Yes', 'No'], num_customers),
        'multiple_lines': np.random.choice(['No phone service', 'No', 'Yes'], num_customers, p=[0.1, 0.5, 0.4]),
        'internet_service': np.random.choice(['DSL', 'Fiber optic', 'No'], num_customers, p=[0.35, 0.45, 0.2]),
        'online_security': np.random.choice(['Yes', 'No', 'No internet service'], num_customers, p=[0.25, 0.55, 0.2]),
        'online_backup': np.random.choice(['Yes', 'No', 'No internet service'], num_customers, p=[0.25, 0.55, 0.2]),
        'device_protection': np.random.choice(['Yes', 'No', 'No internet service'], num_customers, p=[0.25, 0.55, 0.2]),
        'tech_support': np.random.choice(['Yes', 'No', 'No internet service'], num_customers, p=[0.25, 0.55, 0.2]),
        'streaming_tv': np.random.choice(['Yes', 'No', 'No internet service'], num_customers, p=[0.3, 0.5, 0.2]),
        'streaming_movies': np.random.choice(['Yes', 'No', 'No internet service'], num_customers, p=[0.3, 0.5, 0.2]),
        'contract': np.random.choice(['Month-to-month', 'One year', 'Two year'], num_customers, p=[0.5, 0.3, 0.2]),
        'paperless_billing': np.random.choice(['Yes', 'No'], num_customers),
        'payment_method': np.random.choice(['Electronic check', 'Mailed check', 'Bank transfer (automatic)', 'Credit card (automatic)'], num_customers),
        'monthly_charges': np.random.uniform(20, 120, num_customers),
        'total_charges': np.random.uniform(50, 5000, num_customers),
        'churn': np.random.choice(['Yes', 'No'], num_customers, p=[0.25, 0.75]) # 25% churn rate
    }

    df = pd.DataFrame(data)

    # Introduce some correlation between tenure, monthly charges, total charges and churn
    churned_customers_count = (df['churn'] == 'Yes').sum()
    df.loc[df['churn'] == 'Yes', 'tenure'] = np.random.randint(1, 30, churned_customers_count)
    df.loc[df['churn'] == 'Yes', 'monthly_charges'] = np.random.uniform(60, 120, churned_customers_count)
    df.loc[df['churn'] == 'Yes', 'total_charges'] = df.loc[df['churn'] == 'Yes', 'monthly_charges'] * df.loc[df['churn'] == 'Yes', 'tenure'] + np.random.uniform(0, 100, churned_customers_count)

    # Ensure total_charges is always greater than monthly_charges
    mask_total_less_than_monthly = df['total_charges'] < df['monthly_charges']
    num_corrections = mask_total_less_than_monthly.sum()
    if num_corrections > 0:
        df.loc[mask_total_less_than_monthly, 'total_charges'] = df.loc[mask_total_less_than_monthly, 'monthly_charges'] + np.random.uniform(10, 100, num_corrections)

    # Convert total_charges to string with some missing values
    df['total_charges'] = df['total_charges'].astype(str)
    missing_indices = np.random.choice(df.index, int(num_customers * 0.01), replace=False)
    df.loc[missing_indices, 'total_charges'] = ' '

    return df

if __name__ == "__main__":
    df = generate_customer_data()
    df.to_csv('customer_churn_data.csv', index=False)
    print("Synthetic customer churn data generated and saved to customer_churn_data.csv")