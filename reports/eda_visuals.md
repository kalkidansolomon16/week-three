# EDA Visualization Report

This report visualizes the distributions and relationships of key insurance variables.

## 1. Distributions

### Total Premium

The distribution of total premium shows how much revenue is collected per policy.
![Total Premium Distribution](figures/premium_distribution.png)

### Total Claims

The distribution of claims is highly skewed, which is typical for insurance data. We use a log scale to better see the frequency of claims.
![Total Claims Distribution (Log Scale)](figures/claims_distribution.png)

## 2. Categorical Counts

### Policies by Province

Shows the volume of policies sold across different provinces.
![Province Counts](figures/province_counts.png)

### Policies by Vehicle Type

Shows the mix of vehicle types insured.
![Vehicle Type Counts](figures/vehicletype_counts.png)

## 3. Relationships

### Premium vs Claims

A scatter plot to investigate the correlation between premiums collected and claims paid.
![Premium vs Claims](figures/premium_vs_claims.png)

### Premium by Gender

A boxplot showing the spread of premiums for different genders.
![Premium by Gender](figures/premium_by_gender.png)
