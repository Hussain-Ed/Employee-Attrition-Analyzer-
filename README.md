HR Employee Attrition Prediction

This project analyzes employee attrition data and predicts whether an employee is likely to leave the company using machine learning models. It leverages Logistic Regression, Decision Tree, and Random Forest classifiers, along with feature importance visualization.

Table of Contents

Project Overview

Dataset

Preprocessing

Feature Engineering

Scaling

Modeling

Feature Importance Visualization

Evaluation Metrics

Results

Requirements

Usage

Project Overview

The goal of this project is to predict employee attrition based on historical HR data. By identifying employees likely to leave, organizations can take proactive measures to improve retention.

Dataset

The dataset used is WA_Fn-UseC_-HR-Employee-Attrition.csv, which contains employee demographic and professional information. Key columns include:

Age, Gender, Department, JobRole

MonthlyIncome, JobSatisfaction, OverTime, etc.

Target variable: Attrition (Yes = 1, No = 0)

Certain columns like EmployeeCount, EmployeeNumber, Over18, and StandardHours were dropped as they were either constant or irrelevant.

Preprocessing

Checked for missing values (none found).

Encoded categorical variables:

Attrition: Yes → 1, No → 0

Gender: Male → 1, Female → 0

OverTime: Yes → 1, No → 0

Applied one-hot encoding for remaining categorical features.

Feature Engineering

Numerical columns were scaled using StandardScaler for uniformity.

Target variable Attrition separated from features.

Scaling
from sklearn.preprocessing import StandardScaler

scaler = StandardScaler()
num_cols = df.select_dtypes(include=['int64', 'float64']).columns.drop('Attrition')
df[num_cols] = scaler.fit_transform(df[num_cols])

Modeling

Three machine learning models were used:

Logistic Regression

Decision Tree Classifier

Random Forest Classifier

The dataset was split into 80% training and 20% testing sets using stratified sampling.

Feature Importance Visualization

Random Forest and Decision Tree: feature importance directly from feature_importances_.

Logistic Regression: feature importance from absolute values of coefficients.

Plots highlight the top 15 most important features affecting attrition.

Evaluation Metrics

Models were evaluated using:

Accuracy

Precision

Recall

F1 Score

Confusion Matrix

Classification Report

Results
Model	Accuracy	Precision	Recall	F1 Score
Logistic Regression	TBD	TBD	TBD	TBD
Decision Tree	TBD	TBD	TBD	TBD
Random Forest	TBD	TBD	TBD	TBD

Replace TBD with actual values from model output.

Requirements
Python 3.x
numpy
pandas
matplotlib
seaborn
scikit-learn


Install dependencies using:

pip install -r requirements.txt

Usage

Clone the repository.

Place the dataset WA_Fn-UseC_-HR-Employee-Attrition.csv in the project folder.

Run the Python script:

python attrition_prediction.py


View model performance and feature importance plots.
