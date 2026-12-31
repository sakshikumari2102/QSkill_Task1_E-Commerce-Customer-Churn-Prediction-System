# E-Commerce Customer Churn Prediction System (Task 1)

End-to-end machine learning and exploratory data analysis (EDA) workflow in Jupyter Notebook to identify churn drivers, compare classification models, tune hyperparameters, and export a prioritized at-risk customer list.

## Project Overview

Customer retention is typically more cost-effective than acquisition. This project builds a reproducible `scikit-learn` pipeline on `ecommerce_churn.csv` to predict whether a customer will churn (`Churn = 1`) or stay retained (`Churn = 0`), while accounting for missing values, categorical encoding, and class imbalance.

- **Academic / Portfolio Context:** Computer Science & Data Analytics project work (Roll No. `24a12res1080`)
- **Primary Stack:** Python, `pandas`, `NumPy`, `matplotlib`, `seaborn`, `scikit-learn`, `joblib`, Jupyter Notebook

## Dataset Summary

- **File:** `ecommerce_churn.csv`
- **Dimensions:** 5,630 rows × 20 columns
- **Target Distribution (`Churn`):**
  - Retained (`0`): 4,523 customers (80.34%)
  - Churned (`1`): 1,107 customers (19.66%)
- **Missing Values Present (handled via pipeline imputation):**
  - `DaySinceLastOrder`: 312
  - `CouponUsed`: 275
  - `OrderAmountHikeFromlastYear`: 257
  - `HourSpendOnApp`: 255
  - `WarehouseToHome`: 251
  - `OrderCount`: 251
  - `Tenure`: 246

### Key Feature Groups
- **Identifiers & Target:** `CustomerID` (dropped prior to modeling), `Churn`
- **Engagement & Tenure:** `Tenure`, `HourSpendOnApp`, `NumberOfDeviceRegistered`, `OrderCount`, `DaySinceLastOrder`
- **Commerce & Value:** `PreferedOrderCat`, `OrderAmountHikeFromlastYear`, `CouponUsed`, `CashbackAmount`, `PreferredPaymentMode`
- **Profile & Friction:** `PreferredLoginDevice`, `CityTier`, `WarehouseToHome`, `Gender`, `MaritalStatus`, `NumberOfAddress`, `SatisfactionScore`, `Complain`

## Repository Structure

```text
ecommerce-customer-churn-prediction/
├── churn_prediction.ipynb          # End-to-end EDA, feature engineering, tuning & export
├── ecommerce_churn.csv             # Input dataset (5,630 rows x 20 columns)
├── churn_model_ecommerce.joblib    # Saved tuned sklearn pipeline
├── top_25_at_risk_customers.csv    # Highest churn-probability records from test split
├── requirements.txt                # Python dependencies
├── .gitignore                      # Ignored cache/editor files
└── README.md                       # Project documentation
