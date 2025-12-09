# Predictive Modeling Report

This report summarizes the performance of the claim severity models and provides insights into the key risk drivers.

## 1. Model Performance

| Model Type      | Model               | RMSE / Accuracy | R2 / AUC   |
| --------------- | ------------------- | --------------- | ---------- |
| **Severity**    | Random Forest       | 36,901 (RMSE)   | 0.15 (R2)  |
| **Severity**    | XGBoost             | 38,061 (RMSE)   | 0.09 (R2)  |
| **Probability** | XGBoost Classifier  | 99.7% (Acc)     | 0.90 (AUC) |
| **Probability** | Logistic Regression | 99.7% (Acc)     | 0.88 (AUC) |

### Interpretation

- **Severity**: The Random Forest model explains ~15% of the variance. This is typical for high-variance insurance data.
- **Probability**: The classification models have high accuracy due to class imbalance (most policies have no claims). The AUC of 0.90 indicates good discrimination power.

## 2. Feature Importance (SHAP)

We used SHAP (SHapley Additive exPlanations) to understand which features drive the model's predictions.

![SHAP Summary Plot](modeling/shap_summary.png)

### Key Insights

- **Province** and **VehicleType** are consistent drivers of risk.
- **TotalPremium** determines the baseline, but the _margin_ is determined by the claim probability.

## 3. Premium Optimization Framework

We implemented a **Risk-Based Premium** calculation:

`Recommended Premium = P(Claim) * E[Severity | Claim] + Margin`

### Sample Output (Hypothetical)

For a policy with:

- **Predicted Claim Probability**: 2.5%
- **Predicted Severity**: 45,000
- **Risk Premium**: 0.025 \* 45,000 = 1,125

## Recommendations

- **Dynamic Pricing**: Use the **Risk Premium** as a baseline factor. If `Current Premium < Risk Premium`, the policy is underpriced.
- **Segmentation**: Policies in high-risk provinces (identified by SHAP) should have higher base rates.
