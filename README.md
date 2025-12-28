## Customer Churn Prediction (End-to-End ML Project)
### Overview

This project focuses on predicting customer churn using classical machine learning techniques.
The goal was not just to train a model, but to go through the entire ML workflow — from understanding the data to evaluating models and interpreting their failures from a business perspective.

Since missing churned customers is costly in real-world scenarios, the project emphasizes recall and error analysis rather than just accuracy.

### Dataset

Telecom customer churn dataset

~7,000 customer records

Features include customer demographics, service subscriptions, billing details, and contract information

Target variable: Churn (binary)

### What I Did
### Data Cleaning & Preprocessing

Removed identifier columns such as customer ID, which do not add predictive value.

Fixed incorrect data types so numerical features were properly handled.

Encoded categorical variables using one-hot encoding.

Prepared a clean, fully numeric dataset suitable for machine learning models.

### Exploratory Data Analysis

Checked class imbalance between churned and non-churned customers.

Analyzed key features like tenure, monthly charges, and contract type.

Used a small number of meaningful visualizations instead of plotting every feature, focusing only on variables that showed strong signals.

### Modeling

Started with Logistic Regression as a baseline model.

Used a stratified train–test split to preserve class distribution.

Scaled features where required.

Evaluated performance using accuracy, precision, recall, and F1-score.

To explore non-linear patterns, I also trained a Random Forest model.

### Model Comparison

Logistic Regression achieved better recall (≈ 0.56) compared to Random Forest (≈ 0.50).

Random Forest increased false negatives and did not improve overall business-relevant performance.

Based on this comparison, Logistic Regression was chosen as the final model.

This reinforced the idea that more complex models do not always perform better, especially when the underlying signal is largely linear.

### Error Analysis & Insights

Performed detailed analysis on false negatives (customers who churned but were predicted as non-churn).

Observed that many missed churners had:

Higher tenure

Moderate monthly charges

Long-term contracts

These customers appear historically loyal, making their churn harder to detect using static features alone.

### Key Takeaways

Recall is more important than accuracy for churn prediction problems.

Long-tenure and long-contract customers can still churn despite appearing stable.

Static customer attributes have limitations; behavioral or temporal features would likely improve detection.

Model evaluation and reasoning matter more than chasing marginal metric improvements.

### Limitations & Future Work

Add behavioral features such as usage trends or customer support interactions.

Tune prediction thresholds based on business cost.

Explore cost-sensitive learning approaches for real-world deployment.

### Tools Used

Python

Pandas, NumPy

Matplotlib, Seaborn

Scikit-learn

### Final Note

This project was intentionally kept simple and focused on understanding model behavior and decision-making, rather than optimizing for leaderboard performance.
It represents a realistic ML workflow and serves as a strong foundation for more advanced projects.

### How to Run

Open the notebook and run the cells sequentially:


customer_churn_prediction_ml.ipynb
