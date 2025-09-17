"""
Test script to verify dashboard components work correctly.
"""

import pandas as pd
import numpy as np
import pickle
import joblib
import sys
import os

def test_data_loading():
    """Test if all required data files can be loaded."""
    print("Testing data loading...")
    
    try:
        # Test model loading
        model = joblib.load('models/baseline_model.pkl')
        print("✅ Baseline model loaded successfully")
        
        # Test data loading
        X_train = pd.read_csv('data/X_train.csv')
        X_test = pd.read_csv('data/X_test.csv')
        y_train = pd.read_csv('data/y_train.csv').squeeze()
        y_test = pd.read_csv('data/y_test.csv').squeeze()
        print("✅ Training and test data loaded successfully")
        
        # Test explainer loading
        with open('models/model_explainer.pkl', 'rb') as f:
            explainer_data = pickle.load(f)
        print("✅ Explainer data loaded successfully")
        
        # Test fairness analysis loading
        with open('models/fairness_analysis.pkl', 'rb') as f:
            fairness_data = pickle.load(f)
        print("✅ Fairness analysis loaded successfully")
        
        # Test dashboard data loading
        with open('models/dashboard_data.pkl', 'rb') as f:
            dashboard_data = pickle.load(f)
        print("✅ Dashboard data loaded successfully")
        
        return True
        
    except Exception as e:
        print(f"❌ Error loading data: {e}")
        return False

def test_model_prediction():
    """Test if the model can make predictions."""
    print("\nTesting model predictions...")
    
    try:
        model = joblib.load('models/baseline_model.pkl')
        X_test = pd.read_csv('data/X_test.csv')
        
        # Make predictions
        predictions = model.predict(X_test)
        probabilities = model.predict_proba(X_test)
        
        print(f"✅ Model predictions: {len(predictions)} samples")
        print(f"✅ Prediction shape: {predictions.shape}")
        print(f"✅ Probability shape: {probabilities.shape}")
        print(f"✅ Prediction distribution: {np.bincount(predictions)}")
        
        return True
        
    except Exception as e:
        print(f"❌ Error making predictions: {e}")
        return False

def test_explainer():
    """Test if the explainer works."""
    print("\nTesting explainer...")
    
    try:
        with open('models/model_explainer.pkl', 'rb') as f:
            explainer_data = pickle.load(f)
        
        explainer = explainer_data['explainer']
        shap_values = explainer_data['shap_values']
        feature_names = explainer_data['feature_names']
        
        print(f"✅ Explainer loaded successfully")
        print(f"✅ SHAP values shape: {shap_values.shape}")
        print(f"✅ Feature names: {len(feature_names)} features")
        
        return True
        
    except Exception as e:
        print(f"❌ Error with explainer: {e}")
        return False

def test_fairness_analysis():
    """Test if fairness analysis works."""
    print("\nTesting fairness analysis...")
    
    try:
        with open('models/fairness_analysis.pkl', 'rb') as f:
            fairness_data = pickle.load(f)
        
        fairness_metrics = fairness_data['fairness_metrics']
        sensitive_features = fairness_data['sensitive_features']
        
        print(f"✅ Fairness analysis loaded successfully")
        print(f"✅ Sensitive features: {sensitive_features}")
        print(f"✅ Fairness metrics for {len(fairness_metrics)} features")
        
        for feature, metrics in fairness_metrics.items():
            print(f"  - {feature}: DP_diff={metrics['demographic_parity_difference']:.3f}")
        
        return True
        
    except Exception as e:
        print(f"❌ Error with fairness analysis: {e}")
        return False

def main():
    """Run all tests."""
    print("=" * 60)
    print("  Testing Responsible AI Dashboard Components")
    print("=" * 60)
    
    tests = [
        test_data_loading,
        test_model_prediction,
        test_explainer,
        test_fairness_analysis
    ]
    
    passed = 0
    total = len(tests)
    
    for test in tests:
        if test():
            passed += 1
        print()
    
    print("=" * 60)
    print(f"Test Results: {passed}/{total} tests passed")
    
    if passed == total:
        print("✅ All tests passed! Dashboard should work correctly.")
    else:
        print("❌ Some tests failed. Check the errors above.")
    
    return passed == total

if __name__ == "__main__":
    success = main()
    sys.exit(0 if success else 1)
