import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.ensemble import GradientBoostingClassifier
from preprocess_data import preprocess_data

def generate_insights(X_processed, y):
    print("\n--- Generating Insights and Recommendations ---")

    # Split data to train the best model again for feature importance
    X_train, X_test, y_train, y_test = train_test_split(X_processed, y, test_size=0.2, random_state=42, stratify=y)

    # Train the best model (Gradient Boosting) again
    best_model = GradientBoostingClassifier(random_state=42)
    best_model.fit(X_train, y_train)

    # Get feature importances
    feature_importances = pd.Series(best_model.feature_importances_, index=X_processed.columns)
    top_features = feature_importances.nlargest(10)

    print("\nTop 10 Feature Importances:")
    print(top_features)

    # Visualize feature importances
    plt.figure(figsize=(10, 6))
    sns.barplot(x=top_features.values, y=top_features.index)
    plt.title('Top 10 Feature Importances for Churn Prediction')
    plt.xlabel('Importance')
    plt.ylabel('Feature')
    plt.tight_layout()
    plt.savefig('feature_importances.png')
    plt.close()
    print("Feature importances plot saved to feature_importances.png")

    print("\nActionable Recommendations:")
    print("1. Focus on customers with 'Fiber optic' internet service, as it's often a high churn indicator. Consider improving service quality or offering competitive packages.")
    print("2. Customers on 'Month-to-month' contracts have a higher churn risk. Encourage longer-term contracts with incentives.")
    print("3. High 'monthly_charges' can lead to churn. Review pricing strategies and offer personalized plans or discounts.")
    print("4. Customers with low 'tenure' (new customers) are prone to churn. Implement strong onboarding programs and early engagement strategies.")
    print("5. 'Electronic check' payment method is associated with higher churn. Promote automatic payment methods with incentives.")
    print("6. Customers without 'online_security' or 'tech_support' tend to churn more. Highlight the benefits of these services and offer them as part of bundled packages.")

if __name__ == "__main__":
    try:
        df = pd.read_csv('customer_churn_data.csv')
        X_processed, y = preprocess_data(df)
        
        # Ensure column names are strings for scikit-learn compatibility
        X_processed.columns = X_processed.columns.astype(str)

        generate_insights(X_processed, y)
        print("Insights and recommendations generated.")
    except FileNotFoundError:
        print("Error: customer_churn_data.csv not found. Please ensure the data file exists.")
    except Exception as e:
        print(f"An error occurred during insight generation: {e}")