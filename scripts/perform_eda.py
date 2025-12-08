import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
import sys
import os
import numpy as np
from scipy import stats

# Add src to path
sys.path.append(os.path.join(os.path.dirname(__file__), '..', 'src'))
from loader import load_data

def set_style():
    sns.set_theme(style="whitegrid")
    plt.rcParams['figure.figsize'] = (10, 6)

def plot_distribution(df, col, output_path):
    plt.figure()
    sns.histplot(df[col], kde=True, bins=50)
    plt.title(f'Distribution of {col}')
    plt.savefig(output_path)
    plt.close()

def plot_boxplot(df, x_col, y_col, output_path):
    plt.figure()
    sns.boxplot(x=x_col, y=y_col, data=df)
    plt.title(f'{y_col} by {x_col}')
    plt.xticks(rotation=45)
    plt.tight_layout()
    plt.savefig(output_path)
    plt.close()

def plot_time_series(df, date_col, value_col, output_path):
    plt.figure()
    daily_sums = df.groupby(date_col)[value_col].sum().reset_index()
    sns.lineplot(x=date_col, y=value_col, data=daily_sums)
    plt.title(f'Temporal Trend of {value_col}')
    plt.xticks(rotation=45)
    plt.tight_layout()
    plt.savefig(output_path)
    plt.close()

def analyze_loss_ratio(df, group_col):
    # Loss Ratio = TotalClaims / TotalPremium
    # We sum claims and premiums per group then divide
    grouped = df.groupby(group_col)[['TotalClaims', 'TotalPremium']].sum().reset_index()
    grouped['LossRatio'] = grouped['TotalClaims'] / grouped['TotalPremium']
    
    plt.figure()
    sns.barplot(x=group_col, y='LossRatio', data=grouped)
    plt.title(f'Loss Ratio by {group_col}')
    plt.xticks(rotation=45)
    plt.tight_layout()
    plt.savefig(f'reports/figures/loss_ratio_{group_col}.png')
    plt.close()
    
    return grouped

def main():
    set_style()
    data_path = os.path.join(os.path.dirname(__file__), '..', 'data', 'MachineLearningRating_v3.txt')
    print("Loading data...")
    df = load_data(data_path)
    
    if df is None:
        print("Data load failed.")
        return

    print(f"Data Loaded. Shape: {df.shape}")
    print(df.info())

    # --- Data Cleaning & Prep ---
    # Ensure numeric columns are numeric
    num_cols = ['TotalPremium', 'TotalClaims', 'CustomValueEstimate', 'CalculatedPremiumPerTerm']
    for col in num_cols:
        df[col] = pd.to_numeric(df[col], errors='coerce')

    # Basic Cleaning: drop rows where key metrics are NaN?
    # For EDA, we might keep them or drop them. Let's drop them for stats.
    df = df.dropna(subset=['TotalPremium', 'TotalClaims'])

    # --- Descriptive Stats ---
    print("\n--- Descriptive Statistics ---")
    print(df[num_cols].describe())

    # --- Distributions ---
    print("\n--- Generating Distribution Plots ---")
    plot_distribution(df, 'TotalPremium', 'reports/figures/dist_TotalPremium.png')
    plot_distribution(df, 'TotalClaims', 'reports/figures/dist_TotalClaims.png')
    if 'CustomValueEstimate' in df.columns:
        plot_distribution(df, 'CustomValueEstimate', 'reports/figures/dist_CustomValueEstimate.png')

    # --- Outliers ---
    # Boxplots for key vars
    plt.figure()
    sns.boxplot(data=df[['TotalPremium', 'TotalClaims']])
    plt.title("Boxplot of Premium and Claims")
    plt.savefig('reports/figures/boxplot_premium_claims.png')
    plt.close()

    # --- Loss Ratio Analysis ---
    print("\n--- Analyzing Loss Ratios ---")
    # Overall Loss Ratio
    overall_lr = df['TotalClaims'].sum() / df['TotalPremium'].sum()
    print(f"Overall Loss Ratio: {overall_lr:.4f}")

    # By Group
    groups = ['Province', 'VehicleType', 'Gender']
    for group in groups:
        if group in df.columns:
            print(f"Analyzing by {group}...")
            stats_df = analyze_loss_ratio(df, group)
            print(stats_df)

    # --- Temporal Trends ---
    print("\n--- Analyzing Temporal Trends ---")
    if 'TransactionMonth' in df.columns:
        plot_time_series(df, 'TransactionMonth', 'TotalClaims', 'reports/figures/trend_claims.png')
        plot_time_series(df, 'TransactionMonth', 'TotalPremium', 'reports/figures/trend_premium.png')

    # --- Scatter Plots ---
    print("\n--- Generating Scatter Plots ---")
    plt.figure()
    sns.scatterplot(x='TotalPremium', y='TotalClaims', data=df)
    plt.title('TotalPremium vs TotalClaims')
    plt.savefig('reports/figures/scatter_premium_claims.png')
    plt.close()

    # --- Stats ---
    # Fit data?
    # Skewness
    print("\n--- Statistical Checks ---")
    print(f"Skewness of TotalClaims: {df['TotalClaims'].skew()}")
    print(f"Kurtosis of TotalClaims: {df['TotalClaims'].kurt()}")

    # High Risk Vehicles
    if 'make' in df.columns and 'Model' in df.columns:
        df['MakeModel'] = df['make'] + '_' + df['Model']
        risk_df = df.groupby('MakeModel')[['TotalClaims', 'TotalPremium']].sum()
        risk_df['LossRatio'] = risk_df['TotalClaims'] / risk_df['TotalPremium']
        risk_df = risk_df.sort_values('LossRatio', ascending=False)
        print("\nTop 10 High Risk Models (by Loss Ratio, min 1000 Premium):")
        print(risk_df[risk_df['TotalPremium'] > 1000].head(10))
        
        print("\nTop 10 Low Risk Models:")
        print(risk_df[risk_df['TotalPremium'] > 1000].tail(10))

if __name__ == "__main__":
    main()
