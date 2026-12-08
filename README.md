# Customer Churn Prediction

A beginner-friendly Machine Learning project that predicts whether a customer may stop using a service.

**Dataset disclaimer:** The included CSV is synthetic demonstration data created for learning and reproducible execution. It is not real customer data, and its churn reasons are simulated. Results must not be presented as performance for a real company.

## Business Problem

Customer churn means a customer stops using a product or service. Churn can reduce recurring revenue and increase the cost of acquiring replacement customers.

This project predicts churn risk from account and service characteristics, so a business can prioritize appropriate retention outreach.

## Dataset Features

| Feature | Meaning |
|---|---|
| `tenure_months` | How long the customer has stayed |
| `monthly_charges` | Monthly service charges |
| `contract_type` | Month-to-month, one-year, or two-year |
| `internet_service` | Type of internet service |
| `tech_support` | Whether tech support is included |
| `payment_method` | Customer payment method |
| `senior_citizen` | Synthetic demographic indicator |
| `has_dependents` | Whether the customer has dependents |
| `churn` | Target: 1 = churn, 0 = retained |
| `churn_reason` | Synthetic reason label; used for KPI exploration only |

The model excludes `churn_reason` because it is associated with the outcome and would create data leakage. It is used only for descriptive counts in this demonstration.

## Algorithm Used: Logistic Regression

Logistic Regression is a supervised classification algorithm. It estimates the probability that a customer belongs to the churn class.

The pipeline applies One-Hot Encoding to categorical features and imputes/scales numerical features. The classifier uses `class_weight="balanced"` to account for the class distribution during training.

### Pros
- Efficient and fast to train.
- Interpretable baseline.
- Produces churn probabilities.
- Works well when relationships are reasonably simple.

### Cons
- May miss complex nonlinear patterns.
- Needs preprocessing for categorical features.
- Balanced class weights can increase recall while also increasing false positives; threshold and weights should be tuned.

## Alternative Algorithm: Random Forest Classifier

Random Forest combines multiple decision trees and can learn nonlinear relationships and interactions.

### Pros
- Captures complex feature interactions.
- Handles nonlinear patterns.
- Often effective for tabular customer data.

### Cons
- Less interpretable than Logistic Regression.
- Can require more tuning and computation.
- Probability calibration may need checking.

### How the output may change

Logistic Regression estimates risk using a relatively simple weighted combination of features. Random Forest can learn patterns such as a combination of short tenure, high monthly charges, and contract type.

The predicted probability and high-risk customer list may change. Compare both models on the same held-out test set and choose the model based on business-relevant metrics, not accuracy alone.

## Model Evaluation

| Metric | Result on included synthetic data |
|---|---:|
| Accuracy | 0.725 (72.5%) |
| Precision | 0.668 |
| Recall | 0.772 |
| F1 Score | 0.716 |
| ROC-AUC | 0.784 |

- **Accuracy:** share of all customers classified correctly.
- **Precision:** among customers predicted to churn, how many actually churned.
- **Recall:** among actual churners, how many the model identified.
- **F1:** balance between precision and recall.
- **ROC-AUC:** ability to rank churners above retained customers across thresholds.

These metrics are demonstration results from synthetic data and do not represent real business performance.

## Business KPIs

### Dataset churn overview

| KPI | Result |
|---|---:|
| Customers in sample | 1,800 |
| Churned customers | 808 |
| Sample churn rate | 44.9% |

Churn rate is calculated as:

`Churn Rate = Churned Customers / Customers at Start of Period × 100`

For a real business, define the measurement period and customer population consistently.

### Churn reason breakdown

| Reason | Sample count | Potential business action |
|---|---:|---|
| Price | 247 | Review plan fit, transparent pricing, or targeted offers |
| Service quality | 237 | Investigate support/service issues and improve resolution |
| Competitor | 207 | Review competitive value and customer needs |
| Low engagement | 117 | Improve onboarding and relevant engagement |

These counts are generated from simulated labels. In a real project, churn reasons should come from cancellation surveys, customer support records, or other reliable sources. A model's feature importance does not prove a reason caused churn.

### How focusing on a reason may help

If real data shows many cancellations linked to pricing, review whether customers are on suitable plans and test targeted offers. If service quality is a common recorded reason, investigate support response times and recurring service failures. Measure the effect with a controlled retention experiment.

Useful business KPIs include:
- Monthly or annual churn rate.
- Churn rate by contract type and tenure segment.
- Retention campaign conversion rate.
- Customers retained after outreach.
- Retention campaign cost per saved customer.
- Customer lifetime value retained.

## Key Next Action Steps

1. Replace synthetic data with real, privacy-safe historical customer data.
2. Define churn precisely and select a consistent observation period.
3. Prevent data leakage by using only information available before the prediction date.
4. Train and evaluate Logistic Regression.
5. Compare with Random Forest or Gradient Boosting.
6. Select a probability threshold based on retention capacity and business costs.
7. Validate predicted risk and recorded churn reasons with business teams.
8. Run a controlled retention campaign and measure incremental churn reduction.
9. Monitor model performance and retrain as customer behavior changes.

## Project Structure

```text
Customer_Churn_Prediction/
├── data/
│   └── customer_churn_sample.csv
├── Customer_Churn_Prediction.ipynb
├── README.md
└── requirements.txt
```

## Run the Project

```bash
pip install -r requirements.txt
```

Open `Customer_Churn_Prediction.ipynb` in Jupyter Notebook or Google Colab and run the cells from top to bottom.

## Technologies

- Python
- Pandas
- NumPy
- Matplotlib
- Scikit-learn
- Jupyter Notebook
