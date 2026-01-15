# Customer Churn Prediction using Machine Learning

This project predicts whether a customer is likely to churn using machine learning techniques. 
The goal is to help businesses identify customers at risk of leaving and take proactive retention actions.

## Dataset

The dataset used is the Telco Customer Churn dataset, which contains customer demographics, account information, and service usage details.

**Target Variable:**
- `Churn`  
  - 1 → Customer churned  
  - 0 → Customer did not churn

## Tech Stack

- Python 3.10
- Pandas, NumPy
- Scikit-learn
- Matplotlib, Seaborn


## Project Workflow

1. Data loading and inspection  
2. Data cleaning and preprocessing  
3. Encoding categorical variables  
4. Train-test split and feature scaling  
5. Model training:
   - Logistic Regression (baseline)
   - Random Forest (improved model)
6. Model evaluation using accuracy, precision, recall, and F1-score  
7. Feature importance analysis

## Results

- Logistic Regression was used as a baseline model.
- Random Forest achieved better performance, especially in terms of recall for churned customers.
- Recall was prioritized over accuracy due to the business importance of identifying churn-prone customers.

**Key Insights:**
- Customers on month-to-month contracts are more likely to churn.
- Higher monthly charges increase churn probability.
- Longer tenure customers are less likely to churn.

## How to Run

1. Clone the repository
2. Create and activate a virtual environment
3. Install dependencies:
   ```bash
   pip install -r requirements.txt

## Model Evaluation

The models were evaluated using Accuracy, Precision, Recall, F1-score, and ROC–AUC.
ROC–AUC was emphasized due to class imbalance in churn prediction problems.

## Deployment

A Streamlit web application was created to demonstrate how the churn prediction model
could be used by business stakeholders in practice.
