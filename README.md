# Customer Churn Prediction Project

## Overview
This project predicts customer churn using machine learning. It includes:
- Data generation (`generate_data.py`)
- Data preprocessing (`preprocess_data.py`)
- Exploratory analysis (`eda.py`)
- Model training (`model_training.py`)
- Insights generation (`insights.py`)

## Key Findings
- Gradient Boosting model performed best (ROC-AUC: 0.9550)
- Top churn indicators: tenure, monthly_charges, contract type

## Recommendations
1. Focus on customers with:
   - Fiber optic internet service
   - Month-to-month contracts
   - High monthly charges
   - Electronic check payment
2. Improve retention for:
   - Customers without online security
   - Customers without tech support

## Requirements
- Python 3.8+
- Libraries: pandas, numpy, matplotlib, seaborn, scikit-learn

## Usage
1. Generate data: `python generate_data.py`
2. Preprocess: `python preprocess_data.py`
3. Run EDA: `python eda.py`
4. Train models: `python model_training.py`
5. Generate insights: `python insights.py`