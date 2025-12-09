import unittest
import pandas as pd
import numpy as np
import sys
import os

# Add src to path
sys.path.append(os.path.join(os.path.dirname(__file__), '..'))
from src.modeling import DataPreprocessor, train_models, evaluate_models

class TestModeling(unittest.TestCase):
    def setUp(self):
        # Create dummy data
        data = {
            'TotalPremium': np.random.rand(100) * 1000,
            'TotalClaims': np.random.rand(100) * 500,
            'Province': np.random.choice(['A', 'B', 'C'], 100),
            'VehicleType': np.random.choice(['Car', 'Truck'], 100),
            'Gender': np.random.choice(['Male', 'Female'], 100),
            'VehicleIntroDate': pd.date_range(start='2010-01-01', periods=100)
        }
        self.df = pd.DataFrame(data)
        self.df['HasClaim'] = (self.df['TotalClaims'] > 0).astype(int)

    def test_preprocessor(self):
        processor = DataPreprocessor()
        X, y, features = processor.fit_transform(self.df, target_col='TotalClaims')
        
        self.assertEqual(len(X), 100)
        self.assertEqual(len(y), 100)
        # Check if numeric and one-hot features are present (approximate check)
        self.assertTrue(X.shape[1] > 2) 

    def test_training_flow(self):
        processor = DataPreprocessor()
        X, y, features = processor.fit_transform(self.df, target_col='TotalClaims')
        
        # Train
        models = train_models(X[:80], y[:80])
        self.assertTrue('Linear Regression' in models)
        self.assertTrue('Random Forest' in models)
        self.assertTrue('XGBoost' in models)
        
        # Evaluate
        results = evaluate_models(models, X[80:], y[80:])
        self.assertIn('RMSE', results.columns)
        self.assertEqual(len(results), 3)

if __name__ == '__main__':
    unittest.main()
