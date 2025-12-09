import pandas as pd
import numpy as np
from scipy import stats
import sys
import os

# Add src to path
sys.path.append(os.path.join(os.path.dirname(__file__), '..'))
from src.loader import load_data

def calculate_kpis(df):
    """Calculate Margin and Claim flags."""
    # Ensure numeric
    df['TotalPremium'] = pd.to_numeric(df['TotalPremium'], errors='coerce')
    df['TotalClaims'] = pd.to_numeric(df['TotalClaims'], errors='coerce')
    
    # Margin
    df['Margin'] = df['TotalPremium'] - df['TotalClaims']
    
    # Claim Frequency (1 if TotalClaims > 0 else 0)
    df['HasClaim'] = df['TotalClaims'].apply(lambda x: 1 if x > 0 else 0)
    
    return df

def run_tests(df):
    """Run A/B tests for defined hypotheses."""
    results = []
    
    # Check column names (ZipCode might be PostalCode)
    zip_col = 'PostalCode' if 'PostalCode' in df.columns else 'ZipCode'
    if zip_col not in df.columns:
        print(f"Warning: Zip code column not found. Available: {df.columns}")
    
    print(f"Columns: {df.columns.tolist()}")
    
    # 1. Province vs Risk (Frequency & Severity)
    if 'Province' in df.columns:
        # Frequency (Chi-Squared)
        contingency = pd.crosstab(df['Province'], df['HasClaim'])
        chi2, p_val, dof, ex = stats.chi2_contingency(contingency)
        results.append({
            "Hypothesis": "No risk differences across provinces (Frequency)",
            "Test": "Chi-squared",
            "P-Value": p_val,
            "Reject H0": p_val < 0.05,
            "Details": f"Chi2={chi2:.2f}"
        })
        
        # Severity (ANOVA - only for those with claims)
        claims_df = df[df['HasClaim'] == 1]
        groups = [group['TotalClaims'].dropna().values for name, group in claims_df.groupby('Province')]
        if len(groups) > 1:
            f_val, p_val = stats.f_oneway(*groups)
            results.append({
                "Hypothesis": "No risk differences across provinces (Severity)",
                "Test": "ANOVA",
                "P-Value": p_val,
                "Reject H0": p_val < 0.05,
                "Details": f"F={f_val:.2f}"
            })

    # 2. Zip Code vs Risk & Margin
    if zip_col in df.columns:
        # Frequency
        contingency = pd.crosstab(df[zip_col], df['HasClaim'])
        chi2, p_val, _, _ = stats.chi2_contingency(contingency)
        results.append({
            "Hypothesis": f"No risk differences between {zip_col}s (Frequency)",
            "Test": "Chi-squared",
            "P-Value": p_val,
            "Reject H0": p_val < 0.05,
            "Details": f"Chi2={chi2:.2f}"
        })
        
        # Margin (ANOVA - using top 50 zips to avoid memory/noise issues if too many)
        top_zips = df[zip_col].value_counts().head(50).index
        sub_df = df[df[zip_col].isin(top_zips)]
        groups = [group['Margin'].dropna().values for name, group in sub_df.groupby(zip_col)]
        
        if len(groups) > 1:
            f_val, p_val = stats.f_oneway(*groups)
            results.append({
                "Hypothesis": f"No margin difference between {zip_col}s",
                "Test": "ANOVA",
                "P-Value": p_val,
                "Reject H0": p_val < 0.05,
                "Details": f"F={f_val:.2f}"
            })

    # 3. Gender vs Risk
    if 'Gender' in df.columns:
        # Frequency
        contingency = pd.crosstab(df['Gender'], df['HasClaim'])
        chi2, p_val, _, _ = stats.chi2_contingency(contingency)
        results.append({
            "Hypothesis": "No risk difference between Genders (Frequency)",
            "Test": "Chi-squared",
            "P-Value": p_val,
            "Reject H0": p_val < 0.05,
            "Details": f"Chi2={chi2:.2f}"
        })
        
        # Severity (T-test for M/F)
        claims_df = df[df['HasClaim'] == 1]
        # Filter for main genders to avoid noise
        valid_genders = ['Male', 'Female']
        claims_sub = claims_df[claims_df['Gender'].isin(valid_genders)]
        
        groups = [group['TotalClaims'].dropna().values for name, group in claims_sub.groupby('Gender')]
        if len(groups) == 2:
            t_val, p_val = stats.ttest_ind(groups[0], groups[1], equal_var=False)
            results.append({
                "Hypothesis": "No risk difference between Genders (Severity)",
                "Test": "T-test",
                "P-Value": p_val,
                "Reject H0": p_val < 0.05,
                "Details": f"T={t_val:.2f}"
            })

    return results

def generate_report(results, filepath):
    with open(filepath, 'w') as f:
        f.write("# Hypothesis Testing Results\n\n")
        f.write("| Null Hypothesis | Test | P-Value | Significant? | Details |\n")
        f.write("|---|---|---|---|---|\n")
        for r in results:
            sig = "**YES**" if r['Reject H0'] else "NO"
            f.write(f"| {r['Hypothesis']} | {r['Test']} | {r['P-Value']:.4e} | {sig} | {r['Details']} |\n")
        
        f.write("\n## Business Interpretation\n")
        for r in results:
            if r['Reject H0']:
                f.write(f"\n### {r['Hypothesis']}\n")
                f.write(f"**Rejection of Null Hypothesis** (p < 0.05).\n")
                f.write("Evidence suggests statistically significant differences. ")
                if "Province" in r['Hypothesis']:
                    f.write("Regional risk adjustment to premiums may be warranted.\n")
                elif "Zip" in r['Hypothesis'] or "Postal" in r['Hypothesis']:
                    f.write("Granular geographic location impacts risk/margin. Consider zip-code level rating factors.\n")
                elif "Gender" in r['Hypothesis']:
                    f.write("Gender is a significant risk factor. Ensure compliance with regulations before using in pricing.\n")

if __name__ == "__main__":
    data_path = os.path.join(os.path.dirname(__file__), '..', 'data', 'MachineLearningRating_v3.txt')
    if not os.path.exists(data_path):
         print(f"Data not found at {data_path}. Checking local demo data...")
         # Fallback for demo if large file not present, but for now strict.
    
    df = load_data(data_path)
    if df is not None:
        df = calculate_kpis(df)
        results = run_tests(df)
        
        report_path = os.path.join(os.path.dirname(__file__), '..', 'reports', 'hypothesis_results.md')
        os.makedirs(os.path.dirname(report_path), exist_ok=True)
        generate_report(results, report_path)
        print("Analysis complete. Report generated.")
    else:
        print("Data load failed.")
