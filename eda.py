import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

def perform_eda(df):
    print("\n--- Exploratory Data Analysis ---")

    # Display basic information
    print("\nDataset Info:")
    df.info()

    # Display descriptive statistics
    print("\nDescriptive Statistics:")
    print(df.describe())

    # Check for missing values
    print("\nMissing Values:")
    print(df.isnull().sum())

    # Visualize Churn Distribution
    plt.figure(figsize=(6, 4))
    sns.countplot(x='churn', data=df)
    plt.title('Churn Distribution')
    plt.xlabel('Churn')
    plt.ylabel('Count')
    plt.savefig('churn_distribution.png')
    plt.close()
    print("Churn distribution plot saved to churn_distribution.png")

    # Visualize Churn by Gender
    plt.figure(figsize=(7, 5))
    sns.countplot(x='gender', hue='churn', data=df)
    plt.title('Churn by Gender')
    plt.xlabel('Gender')
    plt.ylabel('Count')
    plt.savefig('churn_by_gender.png')
    plt.close()
    print("Churn by gender plot saved to churn_by_gender.png")

    # Visualize Churn by Internet Service
    plt.figure(figsize=(8, 6))
    sns.countplot(x='internet_service', hue='churn', data=df)
    plt.title('Churn by Internet Service')
    plt.xlabel('Internet Service')
    plt.ylabel('Count')
    plt.savefig('churn_by_internet_service.png')
    plt.close()
    print("Churn by internet service plot saved to churn_by_internet_service.png")

    # Visualize Monthly Charges Distribution
    plt.figure(figsize=(10, 6))
    sns.histplot(df['monthly_charges'], bins=30, kde=True)
    plt.title('Distribution of Monthly Charges')
    plt.xlabel('Monthly Charges')
    plt.ylabel('Frequency')
    plt.savefig('monthly_charges_distribution.png')
    plt.close()
    print("Monthly charges distribution plot saved to monthly_charges_distribution.png")

    # Visualize Tenure Distribution
    plt.figure(figsize=(10, 6))
    sns.histplot(df['tenure'], bins=30, kde=True)
    plt.title('Distribution of Tenure')
    plt.xlabel('Tenure (Months)')
    plt.ylabel('Frequency')
    plt.savefig('tenure_distribution.png')
    plt.close()
    print("Tenure distribution plot saved to tenure_distribution.png")

    # Churn Rate by Contract Type
    plt.figure(figsize=(8, 6))
    sns.countplot(x='contract', hue='churn', data=df)
    plt.title('Churn by Contract Type')
    plt.xlabel('Contract Type')
    plt.ylabel('Count')
    plt.savefig('churn_by_contract_type.png')
    plt.close()
    print("Churn by contract type plot saved to churn_by_contract_type.png")

if __name__ == "__main__":
    try:
        df = pd.read_csv('customer_churn_data.csv')
        perform_eda(df)
        print("Exploratory Data Analysis complete.")
    except FileNotFoundError:
        print("Error: customer_churn_data.csv not found. Please ensure the data file exists.")
    except Exception as e:
        print(f"An error occurred during EDA: {e}")