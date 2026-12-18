# Customer Churn Prediction – Engineering Notes

## 1. Data Exploration and Quality Findings

The supplied synthetic telecom customer dataset initially contained 404 records.

During data preparation:

- Removed 4 duplicate records, leaving 400 records.
- Identified `churned` as the target variable.
- Identified 98 churned customers and 302 non-churned customers.
- Selected 10 features for model development.
- Prepared customer data for model training and prediction.

The dataset was split into 320 training records and 80 validation records.

## 2. Key Decisions and Reasons

- **Data cleaning:** Removed duplicate records to avoid giving repeated observations additional influence during training.
- **Feature selection:** Used customer information relevant to churn prediction and excluded the target variable from prediction inputs.
- **Model selection:** Trained Logistic Regression as a baseline model and Random Forest as an alternative classification model.
- **Evaluation metrics:** Used ROC-AUC, accuracy, precision@20%, and recall@20%. Precision and recall at 20% are particularly relevant because the retention team can contact only approximately the top 20% of customers.
- **Model selection:** Selected Logistic Regression based on its stronger ROC-AUC and top-20% precision in the recorded experiment.
- **Preprocessing:** Used a shared preprocessing approach so prediction data receives the transformations required by the trained model.
- **Storage:** Used SQLite and SQLAlchemy to persist prediction inputs and results.

## 3. Model Validation Results

| Metric | Logistic Regression | Random Forest |
|---|---:|---:|
| Accuracy | 0.675 | 0.750 |
| ROC-AUC | 0.7942 | 0.7167 |
| Precision@20% | 0.5625 | 0.4375 |
| Recall@20% | 0.4500 | 0.3500 |

Logistic Regression was selected because it achieved better ROC-AUC and precision among the top 20% highest-risk customers. Although Random Forest achieved higher accuracy, accuracy alone does not reflect the business objective.

Previously, all 8 backend automated tests passed, covering health checks, prediction, training, and prediction history, including successful and invalid-input scenarios.

## 4. Assumptions

- The supplied dataset represents historical customer information.
- `churned` is the target variable and is not available when making predictions.
- Prediction inputs may contain missing or null customer fields, as required by the API specification.
- Churn probability represents the model's estimated likelihood of churn, not a guarantee that a customer will leave.
- Features must be available at the time the prediction is requested. In particular, `retention_call_outcome` requires review to ensure it does not introduce information leakage.

## 5. Future Improvements

- Investigate potential data leakage and improve feature selection.
- Perform additional hyperparameter tuning and model experiments.
- Evaluate model performance on unseen customer data.
- Improve handling of missing and unusual customer values.
- Add model monitoring and version management.
- Improve dashboard visualizations and prediction history filtering.
- Add Docker deployment and CI/CD automation.