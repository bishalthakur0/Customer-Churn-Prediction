import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score
from preprocess_data import preprocess_data # Import the preprocess_data function

def train_and_evaluate_models(X, y):
    print("\n--- Model Development and Evaluation ---")

    # Split data into training and testing sets
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)

    # Define models
    models = {
        'Logistic Regression': LogisticRegression(random_state=42, solver='liblinear'),
        'Random Forest': RandomForestClassifier(random_state=42),
        'Gradient Boosting': GradientBoostingClassifier(random_state=42)
    }

    results = {}

    for name, model in models.items():
        print(f"\nTraining {name}...")
        model.fit(X_train, y_train)
        y_pred = model.predict(X_test)
        y_proba = model.predict_proba(X_test)[:, 1]

        accuracy = accuracy_score(y_test, y_pred)
        precision = precision_score(y_test, y_pred)
        recall = recall_score(y_test, y_pred)
        f1 = f1_score(y_test, y_pred)
        roc_auc = roc_auc_score(y_test, y_proba)

        results[name] = {
            'Accuracy': accuracy,
            'Precision': precision,
            'Recall': recall,
            'F1-Score': f1,
            'ROC-AUC': roc_auc
        }

        print(f"{name} Performance:")
        print(f"  Accuracy: {accuracy:.4f}")
        print(f"  Precision: {precision:.4f}")
        print(f"  Recall: {recall:.4f}")
        print(f"  F1-Score: {f1:.4f}")
        print(f"  ROC-AUC: {roc_auc:.4f}")

    # Select the best model based on ROC-AUC
    best_model_name = max(results, key=lambda k: results[k]['ROC-AUC'])
    print(f"\nBest performing model based on ROC-AUC: {best_model_name}")
    print("Its metrics:")
    for metric, value in results[best_model_name].items():
        print(f"  {metric}: {value:.4f}")

    return models[best_model_name], best_model_name

if __name__ == "__main__":
    try:
        df = pd.read_csv('customer_churn_data.csv')
        X_processed, y = preprocess_data(df)
        
        # Ensure column names are strings for scikit-learn compatibility
        X_processed.columns = X_processed.columns.astype(str)

        best_model, best_model_name = train_and_evaluate_models(X_processed, y)
        print(f"Model training and evaluation complete. Best model: {best_model_name}")
    except FileNotFoundError:
        print("Error: customer_churn_data.csv not found. Please ensure the data file exists.")
    except Exception as e:
        print(f"An error occurred during model training: {e}")