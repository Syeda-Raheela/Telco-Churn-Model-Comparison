# Telco Customer Churn: Machine Learning Model Comparison

Task 02 of the Devixo Solutions AI/ML Internship. Four machine learning models are built and compared to predict whether a telecom customer will leave the company (churn).

## Problem
Binary classification: predict `Churn` (Yes/No) from customer profile, services and billing information.

## Dataset
- [Telco Customer Churn (Kaggle)](https://www.kaggle.com/datasets/blastchar/telco-customer-churn)
- 7,043 customers, 21 columns (7,021 rows after removing duplicates)
- Imbalanced target: about 73.5% stayed, 26.5% churned

## Tools
Python, Pandas, NumPy, Scikit-learn, Matplotlib, Seaborn, Google Colab

## Workflow
1. **Preprocessing:** dropped `customerID`, fixed `TotalCharges` (11 blank values for new customers set to 0), removed 22 duplicates, one-hot encoded categorical features, stratified 80/20 train-test split, scaled features with `StandardScaler`
2. **Models:** Logistic Regression, Decision Tree, Random Forest, KNN
3. **Evaluation:** Accuracy, Precision, Recall, F1 Score, Confusion Matrix
4. **Comparison:** metrics and training time of all models side by side

## Results

| Model | Accuracy | Precision | Recall | F1 Score | Training Time (s) |
|---|---|---|---|---|---|
| **Logistic Regression** | **0.804** | **0.662** | **0.527** | **0.587** | 0.043 |
| Decision Tree | 0.722 | 0.477 | 0.497 | 0.487 | 0.067 |
| Random Forest | 0.782 | 0.623 | 0.449 | 0.522 | 0.726 |
| KNN | 0.752 | 0.537 | 0.468 | 0.500 | 0.002 |

![Confusion matrices](images/confusion_matrices.png)
![Model comparison](images/model_comparison.png)

## Conclusion
Logistic Regression performed best on every metric and was also fast and easy to explain. All models missed about half of the customers who actually churned (low recall), mainly because of the class imbalance.

## Future Work
Hyperparameter tuning (GridSearchCV), handling class imbalance (class weights or SMOTE), threshold adjustment, and testing SVM and XGBoost.

## Files
- `Task02_ML_Model_Comparison_Telco_Churn.ipynb`: full notebook
- `Task02_Report.pdf`: project report
- `data/telco_churn_cleaned.csv`: cleaned dataset

## Author
Syeda Raheela
