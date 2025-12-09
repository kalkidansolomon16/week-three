import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.ensemble import RandomForestRegressor, RandomForestClassifier
from sklearn.metrics import mean_squared_error, r2_score, mean_absolute_error, accuracy_score, f1_score, roc_auc_score
import xgboost as xgb
import shap
import matplotlib.pyplot as plt
import os
import sys

# Add src to path
sys.path.append(os.path.join(os.path.dirname(__file__), '..'))
from src.loader import load_data
from src.hypothesis_testing import calculate_kpis

class DataPreprocessor:
    def __init__(self):
        self.numeric_features = []
        self.categorical_features = []
        self.preprocessor = None

    def fit_transform(self, df, target_col):
        """Preprocess the data for modeling."""
        
        # 1. Feature Engineering (Simplified for now)
        # Calculate Vehicle Age if dates are available
        if 'VehicleIntroDate' in df.columns:
            # Assuming current year is constant or max year in data for consistency
            current_date = pd.to_datetime('now')
            df['VehicleAge'] = (current_date - df['VehicleIntroDate']).dt.days / 365.0
        
        # Drop irrelevant columns for modeling
        drop_cols = ['TransactionMonth', 'VehicleIntroDate', 'TotalPremium', 'TotalClaims', 'Margin', 'HasClaim'] 
        # Note: We keep target_col separate, but drop it from features if it's in the list
        
        # Define features
        features = [c for c in df.columns if c not in drop_cols and c != target_col]
        
        # Identify types
        self.numeric_features = df[features].select_dtypes(include=['int64', 'float64']).columns.tolist()
        self.categorical_features = df[features].select_dtypes(include=['object', 'category']).columns.tolist()

        # Create transformers
        numeric_transformer = Pipeline(steps=[
            ('imputer', SimpleImputer(strategy='median')),
            ('scaler', StandardScaler())
        ])

        categorical_transformer = Pipeline(steps=[
            ('imputer', SimpleImputer(strategy='constant', fill_value='missing')),
            ('onehot', OneHotEncoder(handle_unknown='ignore', sparse_output=False)) # sparse=False for SHAP compatibility
        ])

        self.preprocessor = ColumnTransformer(
            transformers=[
                ('num', numeric_transformer, self.numeric_features),
                ('cat', categorical_transformer, self.categorical_features)
            ])

        X = df[features]
        y = df[target_col]

        # Fit and transform
        X_processed = self.preprocessor.fit_transform(X)
        
        # Get feature names
        try:
            onehot_columns = self.preprocessor.named_transformers_['cat']['onehot'].get_feature_names_out(self.categorical_features)
            self.feature_names = self.numeric_features + list(onehot_columns)
        except:
             self.feature_names = [f"feat_{i}" for i in range(X_processed.shape[1])]

        return X_processed, y, self.feature_names

def train_models(X_train, y_train):
    """Train multiple models."""
    models = {
        'Linear Regression': LinearRegression(),
        'Random Forest': RandomForestRegressor(n_estimators=100, random_state=42, n_jobs=-1),
        'XGBoost': xgb.XGBRegressor(objective='reg:squarederror', n_estimators=100, random_state=42, n_jobs=-1)
    }
    
    trained_models = {}
    for name, model in models.items():
        print(f"Training {name}...")
        model.fit(X_train, y_train)
        trained_models[name] = model
        
    return trained_models

def train_classifiers(X_train, y_train):
    """Train classification models."""
    models = {
        'Logistic Regression': LogisticRegression(max_iter=1000),
        'XGBoost Classifier': xgb.XGBClassifier(use_label_encoder=False, eval_metric='logloss', random_state=42, n_jobs=-1)
    }
    
    trained_models = {}
    for name, model in models.items():
        print(f"Training {name}...")
        model.fit(X_train, y_train)
        trained_models[name] = model
        
    return trained_models

def evaluate_models(models, X_test, y_test, kind='reg'):
    """Evaluate trained models."""
    results = []
    for name, model in models.items():
        y_pred = model.predict(X_test)
        
        if kind == 'reg':
            rmse = np.sqrt(mean_squared_error(y_test, y_pred))
            mae = mean_absolute_error(y_test, y_pred)
            r2 = r2_score(y_test, y_pred)
            results.append({
                'Model': name,
                'RMSE': rmse,
                'MAE': mae,
                'R2': r2
            })
        elif kind == 'class':
            acc = accuracy_score(y_test, y_pred)
            f1 = f1_score(y_test, y_pred)
            try:
                y_prob = model.predict_proba(X_test)[:, 1]
                auc = roc_auc_score(y_test, y_prob)
            except:
                auc = None
            results.append({
                'Model': name,
                'Accuracy': acc,
                'F1': f1,
                'AUC': auc
            })
            
    return pd.DataFrame(results)

def explain_model_shap(model, X_train, X_test, feature_names, output_dir):
    """Generate SHAP summary plot for the best model."""
    # Using a subset for speed if needed
    X_sample = X_test[:100] if len(X_test) > 100 else X_test
    
    try:
        explainer = shap.Explainer(model)
        shap_values = explainer(X_sample)
        
        plt.figure()
        shap.summary_plot(shap_values, X_sample, feature_names=feature_names, show=False)
        plt.tight_layout()
        plt.savefig(os.path.join(output_dir, 'shap_summary.png'))
        plt.close()
        print(f"SHAP summary plot saved to {output_dir}")
    except Exception as e:
        print(f"SHAP analysis failed: {e}")

if __name__ == "__main__":
    data_path = os.path.join(os.path.dirname(__file__), '..', 'data', 'MachineLearningRating_v3.txt')
    output_dir = os.path.join(os.path.dirname(__file__), '..', 'reports', 'modeling')
    os.makedirs(output_dir, exist_ok=True)
    
    print("Loading data...")
    df = load_data(data_path)
    
    if df is not None:
        # Calculate Columns like TotalClaims
        df = calculate_kpis(df)
        
        # 1. Preprocessing (Global to ensure feature alignment)
        print("Preprocessing data (Global fit)...")
        processor = DataPreprocessor()
        # Fit on full data to establish feature space
        # We need to handle target columns carefully. fit_transform expects a target if we want to return y.
        # But here we have two targets. Let's just fit_transform for features first?
        # Our DataPreprocessor returns X, y. 
        # Let's modify it or just use it for one target and ignore y.
        X_full, _, feature_names = processor.fit_transform(df, target_col='TotalClaims') # target_col doesn't affect X features
        
        # 2. Severity Modeling (Claims > 0)
        print("--- Severity Modeling (Claims > 0) ---")
        # Align indices
        mask_claims = (df['TotalClaims'] > 0)
        X_sev = X_full[mask_claims]
        y_sev = df.loc[mask_claims, 'TotalClaims']
        
        print(f"Data for Severity Model: {X_sev.shape}")
        
        X_train_s, X_test_s, y_train_s, y_test_s = train_test_split(X_sev, y_sev, test_size=0.2, random_state=42)
        
        models_sev = train_models(X_train_s, y_train_s)
        results_sev = evaluate_models(models_sev, X_test_s, y_test_s, kind='reg')
        print(results_sev)
        results_sev.to_csv(os.path.join(output_dir, 'severity_results.csv'), index=False)

        # 3. Probability Modeling (HasClaim)
        print("\n--- Probability Modeling (HasClaim) ---")
        y_prob = df['HasClaim']
        # X_prob is just X_full
        
        X_train_p, X_test_p, y_train_p, y_test_p = train_test_split(X_full, y_prob, test_size=0.2, random_state=42)
        
        models_prob = train_classifiers(X_train_p, y_train_p)
        results_prob = evaluate_models(models_prob, X_test_p, y_test_p, kind='class')
        print(results_prob)
        results_prob.to_csv(os.path.join(output_dir, 'probability_results.csv'), index=False)
        
        # 4. Premium Calculation Example
        best_prob_model = models_prob['XGBoost Classifier']
        best_sev_model = models_sev['Random Forest'] 
        
        # Get probabilities
        probs = best_prob_model.predict_proba(X_test_p)[:, 1]
        
        # Get severity estimates 
        # Now X_test_p has same columns as X_train_s because they come from same X_full!
        predicted_severity = best_sev_model.predict(X_test_p)
        
        # Risk Premium = Prob * Severity
        risk_premiums = probs * predicted_severity
        
        # Create a sample output dataframe
        sample_output = pd.DataFrame({
            'Actual_HasClaim': y_test_p.values,
            'Pred_Prob': probs,
            'Pred_Severity': predicted_severity,
            'Risk_Premium': risk_premiums
        })
        
        print("\nSample Risk Premiums (Top 5):")
        print(sample_output.head())
        sample_output.to_csv(os.path.join(output_dir, 'premium_sample.csv'), index=False)

        # Explanation (XGBoost Classifier)
        if 'XGBoost Classifier' in models_prob:
             print("Running SHAP analysis on XGBoost Classifier...")
             print(f"Feature names len: {len(feature_names)}")
             if X_test_p.shape[1] != len(feature_names):
                 feature_names = [f"feat_{i}" for i in range(X_test_p.shape[1])]
             
             X_test_df = pd.DataFrame(X_test_p, columns=feature_names)
             explain_model_shap(best_prob_model, X_train_p, X_test_df, feature_names, output_dir)
             
    else:
        print("Failed to load data.")
