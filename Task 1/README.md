# E-Commerce Customer Churn Prediction System (Task 1)

End-to-end Jupyter Notebook pipeline for customer churn EDA, feature engineering, model comparison, hyperparameter tuning, and at-risk customer export.

## Project Structure
- `churn_prediction.ipynb` — Cleaning, EDA, feature engineering, training, evaluation, and export
- `ecommerce_churn.csv` — Dataset (5,630 rows × 20 columns)
- `churn_model_ecommerce.joblib` — Saved tuned pipeline
- `top_25_at_risk_customers.csv` — Highest churn-probability customers from test set
- `requirements.txt` — Python dependencies

## How to Run
```bash
pip install -r requirements.txt
jupyter notebook churn_prediction.ipynb