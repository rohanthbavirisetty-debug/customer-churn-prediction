
# Customer Churn Prediction

## Project Overview
This project uses Machine Learning to predict whether a customer is likely to leave a telecommunications company.

The goal is to help businesses identify customers who may churn and take steps to improve customer retention.

## Problem Statement
Customer churn is a major challenge for subscription-based businesses. This project analyzes customer information and predicts the likelihood of churn using classification algorithms.

## Dataset
- Dataset: IBM Telco Customer Churn
- Total records: 7,043
- Total features: 21
- Target variable: Churn

## Technologies Used
- Python
- Pandas
- NumPy
- Matplotlib
- Seaborn
- Scikit-learn
- Streamlit
- Joblib

## Machine Learning Models
1. Logistic Regression
2. Random Forest Classifier

Logistic Regression performed better in the evaluated metrics and was selected for the Streamlit application.

## Model Performance

| Metric | Logistic Regression |
|---|---:|
| Accuracy | 80.55% |
| ROC-AUC | 0.8421 |
| Churn Precision | 66% |
| Churn Recall | 56% |
| Churn F1-score | 60% |

A threshold of 0.35 was also explored to improve churn detection recall to approximately 71%, with a corresponding reduction in overall accuracy.

## Application Features
- Customer information input
- Churn probability prediction
- Customer risk classification
- Stay or churn prediction result
- Interactive Streamlit interface

## Project Structure

customer-churn-app/
│
├── app.py
├── churn_model.pkl
├── churn_threshold.pkl
├── requirements.txt
└── README.md

## How to Run

1. Clone the repository.
2. Create a virtual environment.
3. Install dependencies:

   pip install -r requirements.txt

4. Run the application:

   streamlit run app.py

## Future Improvements
- Hyperparameter tuning
- Better feature engineering
- Model explainability
- Deployment using Streamlit Community Cloud
- More comprehensive model evaluation

## Author
B.Tech Computer Science Student

