# Income Classification ML Project

## A. Problem Statement

The objective of this project is to develop and compare five machine learning classification models with the help of UCI dataset.

The task is to predict whether an individual's annual income exceeds $50,000 based on demographic, education, employment and other census-related characteristics.

This project uses 2,000 instances and 14 predictor features.

The five classification models implemented are:

1. Logistic Regression
2. Decision Tree Classifier
3. K-Nearest Neighbor Classifier
4. Gaussian Naive Bayes
5. Random Forest Classifier

The models are evaluated using:

1. Accuracy
2. AUC Score
3. Precision
4. Recall
5. F1 Score
6. Matthews Correlation Coefficient (MCC)

---

## B. Dataset Description

Income prediction Dataset  contains:

- 2000 instances
- 14 predictor features
- Binary classification target

The objective is to predict whether an individual's annual income exceeds $50,000 based on the given predictor features.

| Property | Value |
|---|---:|
| Instances Used | 2,000 |
| Predictor Features | 14 |
| Target | Income > $50K |
| Problem Type | Binary Classification |
| Training Instances | 1,600 |
| Testing Instances | 400 |
| Train/Test Ratio | 80/20 |
| Random State | 42 |

### Features

The 14 predictor features are:

1. Age (age)
2. Workclass (workclass)
3. Final Weight (fnlwgt)
4. Education (education)
5. Education Level (education-num)
6. Marital Status (marital-status)
7. Occupation (occupation)
8. Relationship (relationship)
9. Race (race)
10. Sex (sex)
11. Capital Gain (capital-gain)
12. Capotal Loss (capital-loss)
13. Hours per Week (hours-per-week)
14. Native Country (native-country)

### Target

The target variable is income.

The two classes are:

- <=50K
- >50K

For machine learning:

- <=50K = 0
- >50K = 1

### Data Preprocessing

The dataset contains both numerical and categorical features.

Numerical features are processed using:

1. Median imputation
2. StandardScaler

Categorical features are processed using:

1. Most-frequent-value imputation
2. One-hot encoding

The preprocessing is implemented using scikit-learn pipelines.


---

## C. GitHub Repository Link

GitHub Repository:

PASTE YOUR GITHUB LINK HERE

Example:

https://github.com/YOUR_USERNAME/adult-income-ml

---

## D. Models Used


## Model Comparison

Following table contains the results obtained on the same test set.
| ML Model Name | Accuracy | AUC | Precision | Recall | F1 | MCC | Average Score 
|---|---|---|---|---|---|---|---:|
|1. Logistic Regression | 0.8425 | 0.9008 | 0.7308 | 0.5758 | 0.6441 | 0.5511 | 0.7075 |
|2. Decision Tree Classifier | 0.7875 | 0.7010 | 0.5714 | 0.5657 | 0.5685 | 0.4276 | 0.6036 |
|3. K-Nearest Neighbor Classifier | 0.8200 | 0.8484 | 0.6667 | 0.5455 | 0.6000 | 0.4894 | 0.6617 |
|4. Gaussian Naive Bayes | 0.3200 | 0.5584 | 0.2591 | 0.9394 | 0.4061 | 0.0792 | 0.427 |
|5. Random Forest Classifier | 0.8475 | 0.8945 | 0.7317 | 0.6061 | 0.6630 | 0.5697 | 0.7188 |

The overall winner is selected using the average of the six evaluation metrics:
Average Score =  (Accuracy + AUC + Precision + Recall + F1 + MCC) / 6
The model with the highest average score is considered the overall winner.


## Observations on Model Performance

| ML Model Name | Observation about model performance
|---|---:|
|1. Logistic Regression | Logistic Regression provides a strong linear classification baseline. After one-hot encoding the categorical variables and standardizing the numerical variables, the model can identify important linear relationships between education, employment, demographics and income. |
|2. Decision Tree Classifier | Decision Tree can capture nonlinear relationships and interactions between features. However, a single decision tree can be sensitive to the training data and can overfit if its complexity is not controlled. |
|3. K-Nearest Neighbor Classifier | KNN makes predictions using observations that are close to the test observation. Standardization is important because the numerical variables have different scales. One-hot encoding also increases dimensionality, which can affect distance-based classification. |
|4. Gaussian Naive Bayes | Gaussian Naive Bayes is computationally efficient and provides a useful probabilistic baseline. However, its conditional-independence assumption may not fully represent relationships between variables in the Adult Income dataset. |
|5. Random Forest Classifier | Random Forest is an ensemble model that combines many decision trees. It can capture nonlinear relationships and feature interactions and is generally well suited to structured tabular data. |
| Overall Winner for this dataset | Random Forest provided the highest Average Score: 0.7188

## Overall Winner for the Dataset


### Overall Winner : Random Forest | Average Score: 0.7188


---
