import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import os
import sys

# Add src to path
sys.path.append(os.path.join(os.path.dirname(__file__), '..'))
from src.loader import load_data
from src.hypothesis_testing import calculate_kpis

def set_style():
    """Set the aesthetic style of the plots."""
    sns.set_theme(style="whitegrid")
    plt.rcParams["figure.figsize"] = (10, 6)

def plot_distributions(df, output_dir):
    """Plot distributions of key numerical variables."""
    # Premium Distribution
    plt.figure()
    sns.histplot(df['TotalPremium'], bins=50, kde=True, color='skyblue')
    plt.title('Distribution of Total Premium')
    plt.xlabel('Total Premium')
    plt.ylabel('Frequency')
    plt.savefig(os.path.join(output_dir, 'premium_distribution.png'))
    plt.close()

    # Claims Distribution (Log scale for better visibility due to fat tail)
    plt.figure()
    sns.histplot(df['TotalClaims'], bins=50, kde=False, color='salmon')
    plt.title('Distribution of Total Claims (Log Scale)')
    plt.xlabel('Total Claims')
    plt.yscale('log')
    plt.ylabel('Frequency (Log)')
    plt.savefig(os.path.join(output_dir, 'claims_distribution.png'))
    plt.close()

def plot_categoricals(df, output_dir):
    """Plot counts of key categorical variables."""
    # Province Counts
    if 'Province' in df.columns:
        plt.figure()
        sns.countplot(y=df['Province'], order=df['Province'].value_counts().index, palette='viridis')
        plt.title('Count of Policies by Province')
        plt.xlabel('Count')
        plt.ylabel('Province')
        plt.tight_layout()
        plt.savefig(os.path.join(output_dir, 'province_counts.png'))
        plt.close()

    # Vehicle Type Counts
    if 'VehicleType' in df.columns:
        plt.figure()
        sns.countplot(y=df['VehicleType'], order=df['VehicleType'].value_counts().index, palette='magma')
        plt.title('Count of Policies by Vehicle Type')
        plt.xlabel('Count')
        plt.ylabel('Vehicle Type')
        plt.tight_layout()
        plt.savefig(os.path.join(output_dir, 'vehicletype_counts.png'))
        plt.close()

def plot_relationships(df, output_dir):
    """Plot relationships between variables."""
    # Premium vs Claims
    plt.figure()
    sns.scatterplot(x='TotalPremium', y='TotalClaims', data=df, alpha=0.5)
    plt.title('Total Premium vs Total Claims')
    plt.xlabel('Total Premium')
    plt.ylabel('Total Claims')
    plt.savefig(os.path.join(output_dir, 'premium_vs_claims.png'))
    plt.close()

    # Premium by Gender
    if 'Gender' in df.columns:
        plt.figure()
        sns.boxplot(x='Gender', y='TotalPremium', data=df, palette="Set2")
        plt.title('Total Premium Distribution by Gender')
        plt.savefig(os.path.join(output_dir, 'premium_by_gender.png'))
        plt.close()

if __name__ == "__main__":
    data_path = os.path.join(os.path.dirname(__file__), '..', 'data', 'MachineLearningRating_v3.txt')
    output_dir = os.path.join(os.path.dirname(__file__), '..', 'reports', 'figures')
    os.makedirs(output_dir, exist_ok=True)
    
    set_style()
    
    print("Loading data...")
    df = load_data(data_path)
    
    if df is not None:
        print("Calculating KPIs...")
        df = calculate_kpis(df)
        
        print("Generating plots...")
        plot_distributions(df, output_dir)
        plot_categoricals(df, output_dir)
        plot_relationships(df, output_dir)
        
        print(f"Plots saved to {output_dir}")
    else:
        print("Failed to load data.")
