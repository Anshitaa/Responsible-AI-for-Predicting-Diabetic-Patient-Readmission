"""
Simplified fairness analysis module for diabetic patient readmission prediction.
Focuses on bias audit without complex mitigation algorithms.
"""

import pandas as pd
import numpy as np
import pickle
import joblib
import matplotlib.pyplot as plt
import seaborn as sns
from fairlearn.metrics import (
    demographic_parity_difference, demographic_parity_ratio,
    equalized_odds_difference, equalized_odds_ratio,
    selection_rate, false_positive_rate, false_negative_rate
)
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score
import warnings
warnings.filterwarnings('ignore')


class SimpleFairnessAnalyzer:
    """
    Simplified class for fairness analysis without bias mitigation.
    """
    
    def __init__(self, model, X_train, X_test, y_train, y_test, sensitive_features):
        """
        Initialize the SimpleFairnessAnalyzer.
        
        Args:
            model: Trained model
            X_train, X_test: Training and test features
            y_train, y_test: Training and test targets
            sensitive_features: List of sensitive feature names
        """
        self.model = model
        self.X_train = X_train
        self.X_test = X_test
        self.y_train = y_train
        self.y_test = y_test
        self.sensitive_features = sensitive_features
        
        # Store predictions
        self.y_pred_test = None
        
        # Store fairness metrics
        self.fairness_metrics = {}
        
    def get_predictions(self):
        """
        Get model predictions for test set.
        """
        print("Computing model predictions...")
        
        self.y_pred_test = self.model.predict(self.X_test)
        
        print("Predictions computed successfully!")
    
    def compute_fairness_metrics(self, sensitive_feature):
        """
        Compute fairness metrics for a specific sensitive feature.
        
        Args:
            sensitive_feature: Name of the sensitive feature
            
        Returns:
            dict: Dictionary of fairness metrics
        """
        if self.y_pred_test is None:
            self.get_predictions()
        
        # Get sensitive feature values
        sensitive_values = self.X_test[sensitive_feature]
        
        # Compute fairness metrics
        metrics = {}
        
        # Demographic Parity
        metrics['demographic_parity_difference'] = demographic_parity_difference(
            self.y_test, self.y_pred_test, sensitive_features=sensitive_values
        )
        metrics['demographic_parity_ratio'] = demographic_parity_ratio(
            self.y_test, self.y_pred_test, sensitive_features=sensitive_values
        )
        
        # Equalized Odds
        metrics['equalized_odds_difference'] = equalized_odds_difference(
            self.y_test, self.y_pred_test, sensitive_features=sensitive_values
        )
        metrics['equalized_odds_ratio'] = equalized_odds_ratio(
            self.y_test, self.y_pred_test, sensitive_features=sensitive_values
        )
        
        # Selection rates by group
        selection_rates = {}
        for group in sensitive_values.unique():
            group_mask = sensitive_values == group
            group_y_test = self.y_test[group_mask]
            group_y_pred = self.y_pred_test[group_mask]
            
            selection_rates[group] = selection_rate(group_y_test, group_y_pred)
        
        metrics['selection_rates'] = selection_rates
        
        # Accuracy by group
        accuracy_by_group = {}
        for group in sensitive_values.unique():
            group_mask = sensitive_values == group
            group_y_test = self.y_test[group_mask]
            group_y_pred = self.y_pred_test[group_mask]
            
            accuracy_by_group[group] = accuracy_score(group_y_test, group_y_pred)
        
        metrics['accuracy_by_group'] = accuracy_by_group
        
        # Precision and Recall by group
        precision_by_group = {}
        recall_by_group = {}
        
        for group in sensitive_values.unique():
            group_mask = sensitive_values == group
            group_y_test = self.y_test[group_mask]
            group_y_pred = self.y_pred_test[group_mask]
            
            if len(np.unique(group_y_test)) > 1:  # Check if both classes exist
                precision_by_group[group] = precision_score(group_y_test, group_y_pred, zero_division=0)
                recall_by_group[group] = recall_score(group_y_test, group_y_pred, zero_division=0)
            else:
                precision_by_group[group] = 0
                recall_by_group[group] = 0
        
        metrics['precision_by_group'] = precision_by_group
        metrics['recall_by_group'] = recall_by_group
        
        return metrics
    
    def analyze_all_sensitive_features(self):
        """
        Analyze fairness across all sensitive features.
        
        Returns:
            dict: Fairness metrics for all sensitive features
        """
        print("Analyzing fairness across all sensitive features...")
        
        all_metrics = {}
        
        for feature in self.sensitive_features:
            if feature in self.X_test.columns:
                print(f"Analyzing {feature}...")
                all_metrics[feature] = self.compute_fairness_metrics(feature)
            else:
                print(f"Warning: {feature} not found in test data")
        
        self.fairness_metrics = all_metrics
        return all_metrics
    
    def plot_fairness_analysis(self, sensitive_feature, save_path=None):
        """
        Plot fairness analysis for a specific sensitive feature.
        
        Args:
            sensitive_feature: Name of the sensitive feature
            save_path: Path to save the plot
        """
        if sensitive_feature not in self.fairness_metrics:
            print(f"No metrics found for {sensitive_feature}")
            return
        
        metrics = self.fairness_metrics[sensitive_feature]
        
        fig, axes = plt.subplots(2, 2, figsize=(15, 12))
        fig.suptitle(f'Fairness Analysis - {sensitive_feature}', fontsize=16)
        
        # Selection rates by group
        selection_rates = metrics['selection_rates']
        groups = list(selection_rates.keys())
        rates = list(selection_rates.values())
        
        axes[0, 0].bar(groups, rates, color='skyblue', alpha=0.7)
        axes[0, 0].set_title('Selection Rates by Group')
        axes[0, 0].set_ylabel('Selection Rate')
        axes[0, 0].tick_params(axis='x', rotation=45)
        
        # Accuracy by group
        accuracy_by_group = metrics['accuracy_by_group']
        groups = list(accuracy_by_group.keys())
        accuracies = list(accuracy_by_group.values())
        
        axes[0, 1].bar(groups, accuracies, color='lightgreen', alpha=0.7)
        axes[0, 1].set_title('Accuracy by Group')
        axes[0, 1].set_ylabel('Accuracy')
        axes[0, 1].tick_params(axis='x', rotation=45)
        
        # Precision by group
        precision_by_group = metrics['precision_by_group']
        groups = list(precision_by_group.keys())
        precisions = list(precision_by_group.values())
        
        axes[1, 0].bar(groups, precisions, color='orange', alpha=0.7)
        axes[1, 0].set_title('Precision by Group')
        axes[1, 0].set_ylabel('Precision')
        axes[1, 0].tick_params(axis='x', rotation=45)
        
        # Recall by group
        recall_by_group = metrics['recall_by_group']
        groups = list(recall_by_group.keys())
        recalls = list(recall_by_group.values())
        
        axes[1, 1].bar(groups, recalls, color='pink', alpha=0.7)
        axes[1, 1].set_title('Recall by Group')
        axes[1, 1].set_ylabel('Recall')
        axes[1, 1].tick_params(axis='x', rotation=45)
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
        plt.show()
    
    def create_fairness_summary(self):
        """
        Create a summary of fairness metrics across all sensitive features.
        
        Returns:
            pd.DataFrame: Summary dataframe
        """
        summary_data = []
        
        for feature, metrics in self.fairness_metrics.items():
            summary_data.append({
                'sensitive_feature': feature,
                'demographic_parity_difference': metrics['demographic_parity_difference'],
                'demographic_parity_ratio': metrics['demographic_parity_ratio'],
                'equalized_odds_difference': metrics['equalized_odds_difference'],
                'equalized_odds_ratio': metrics['equalized_odds_ratio']
            })
        
        summary_df = pd.DataFrame(summary_data)
        return summary_df
    
    def save_fairness_analysis(self, save_path):
        """
        Save fairness analysis results.
        
        Args:
            save_path: Path to save the analysis
        """
        analysis_data = {
            'fairness_metrics': self.fairness_metrics,
            'sensitive_features': self.sensitive_features,
            'model': self.model
        }
        
        with open(save_path, 'wb') as f:
            pickle.dump(analysis_data, f)
        
        print(f"Fairness analysis saved to {save_path}")


def main():
    """
    Main function to run simplified fairness analysis.
    """
    print("Starting simplified fairness analysis...")
    
    # Load model and data
    model = joblib.load('models/baseline_model.pkl')
    X_train = pd.read_csv('data/X_train.csv')
    X_test = pd.read_csv('data/X_test.csv')
    y_train = pd.read_csv('data/y_train.csv').squeeze()
    y_test = pd.read_csv('data/y_test.csv').squeeze()
    
    # Load sensitive features info
    with open('data/sensitive_features_info.pkl', 'rb') as f:
        sensitive_info = pickle.load(f)
    
    sensitive_features = sensitive_info['sensitive_features']
    
    # Initialize fairness analyzer
    analyzer = SimpleFairnessAnalyzer(model, X_train, X_test, y_train, y_test, sensitive_features)
    
    # Analyze fairness
    fairness_metrics = analyzer.analyze_all_sensitive_features()
    
    # Create plots for each sensitive feature
    for feature in sensitive_features:
        if feature in X_test.columns:
            print(f"Creating fairness plots for {feature}...")
            analyzer.plot_fairness_analysis(
                feature, 
                save_path=f'models/fairness_analysis_{feature}.png'
            )
    
    # Create fairness summary
    summary_df = analyzer.create_fairness_summary()
    print("\nFairness Summary:")
    print(summary_df)
    
    # Save results
    analyzer.save_fairness_analysis('models/fairness_analysis.pkl')
    
    print("\nSimplified fairness analysis completed successfully!")
    
    return analyzer


if __name__ == "__main__":
    main()
