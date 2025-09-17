"""
Fairness analysis module for diabetic patient readmission prediction.
Integrates Fairlearn for bias audit and mitigation.
"""

import pandas as pd
import numpy as np
import pickle
import joblib
import matplotlib.pyplot as plt
import seaborn as sns
import plotly.graph_objects as go
import plotly.express as px
from plotly.subplots import make_subplots
from fairlearn.metrics import (
    demographic_parity_difference, demographic_parity_ratio,
    equalized_odds_difference, equalized_odds_ratio,
    selection_rate, false_positive_rate, false_negative_rate
)
from fairlearn.postprocessing import ThresholdOptimizer
from fairlearn.reductions import ExponentiatedGradient, DemographicParity, EqualizedOdds
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score
import warnings
warnings.filterwarnings('ignore')


class FairnessAnalyzer:
    """
    Class for fairness analysis and bias mitigation.
    """
    
    def __init__(self, model, X_train, X_test, y_train, y_test, sensitive_features):
        """
        Initialize the FairnessAnalyzer.
        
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
        self.y_pred_train = None
        self.y_pred_test = None
        self.y_pred_proba_train = None
        self.y_pred_proba_test = None
        
        # Store fairness metrics
        self.fairness_metrics = {}
        
    def get_predictions(self):
        """
        Get model predictions for training and test sets.
        """
        print("Computing model predictions...")
        
        self.y_pred_train = self.model.predict(self.X_train)
        self.y_pred_test = self.model.predict(self.X_test)
        self.y_pred_proba_train = self.model.predict_proba(self.X_train)[:, 1]
        self.y_pred_proba_test = self.model.predict_proba(self.X_test)[:, 1]
        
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
    
    def mitigate_bias(self, sensitive_feature, constraint_type='demographic_parity'):
        """
        Apply bias mitigation using Fairlearn.
        
        Args:
            sensitive_feature: Name of the sensitive feature
            constraint_type: Type of constraint ('demographic_parity' or 'equalized_odds')
            
        Returns:
            tuple: (mitigated_model, mitigated_predictions, mitigated_metrics)
        """
        print(f"Applying bias mitigation for {sensitive_feature} using {constraint_type}...")
        
        # Get sensitive feature values
        sensitive_values_train = self.X_train[sensitive_feature]
        sensitive_values_test = self.X_test[sensitive_feature]
        
        # Choose constraint
        if constraint_type == 'demographic_parity':
            constraint = DemographicParity()
        elif constraint_type == 'equalized_odds':
            constraint = EqualizedOdds()
        else:
            raise ValueError("constraint_type must be 'demographic_parity' or 'equalized_odds'")
        
        # Create mitigated model
        mitigated_model = ExponentiatedGradient(
            estimator=self.model,
            constraints=constraint,
            eps=0.01
        )
        
        # Fit the mitigated model
        mitigated_model.fit(self.X_train, self.y_train, sensitive_features=sensitive_values_train)
        
        # Get predictions
        y_pred_mitigated = mitigated_model.predict(self.X_test)
        # For ExponentiatedGradient, we need to use the underlying estimator for probabilities
        y_pred_proba_mitigated = mitigated_model.estimator_.predict_proba(self.X_test)[:, 1]
        
        # Compute fairness metrics for mitigated model
        mitigated_metrics = {}
        
        # Demographic Parity
        mitigated_metrics['demographic_parity_difference'] = demographic_parity_difference(
            self.y_test, y_pred_mitigated, sensitive_features=sensitive_values_test
        )
        mitigated_metrics['demographic_parity_ratio'] = demographic_parity_ratio(
            self.y_test, y_pred_mitigated, sensitive_features=sensitive_values_test
        )
        
        # Equalized Odds
        mitigated_metrics['equalized_odds_difference'] = equalized_odds_difference(
            self.y_test, y_pred_mitigated, sensitive_features=sensitive_values_test
        )
        mitigated_metrics['equalized_odds_ratio'] = equalized_odds_ratio(
            self.y_test, y_pred_mitigated, sensitive_features=sensitive_values_test
        )
        
        # Performance metrics
        mitigated_metrics['accuracy'] = accuracy_score(self.y_test, y_pred_mitigated)
        mitigated_metrics['precision'] = precision_score(self.y_test, y_pred_mitigated)
        mitigated_metrics['recall'] = recall_score(self.y_test, y_pred_mitigated)
        mitigated_metrics['f1_score'] = f1_score(self.y_test, y_pred_mitigated)
        mitigated_metrics['auc_roc'] = roc_auc_score(self.y_test, y_pred_proba_mitigated)
        
        print("Bias mitigation completed!")
        print(f"Mitigated model performance:")
        print(f"  - Accuracy: {mitigated_metrics['accuracy']:.4f}")
        print(f"  - AUC-ROC: {mitigated_metrics['auc_roc']:.4f}")
        print(f"  - Demographic Parity Difference: {mitigated_metrics['demographic_parity_difference']:.4f}")
        print(f"  - Equalized Odds Difference: {mitigated_metrics['equalized_odds_difference']:.4f}")
        
        return mitigated_model, y_pred_mitigated, mitigated_metrics
    
    def compare_models(self, sensitive_feature, mitigated_model, mitigated_predictions, mitigated_metrics):
        """
        Compare original and mitigated models.
        
        Args:
            sensitive_feature: Name of the sensitive feature
            mitigated_model: Mitigated model
            mitigated_predictions: Mitigated predictions
            mitigated_metrics: Mitigated metrics
            
        Returns:
            pd.DataFrame: Comparison dataframe
        """
        # Get original metrics
        original_metrics = self.fairness_metrics[sensitive_feature]
        
        # Create comparison dataframe
        comparison_data = []
        
        # Demographic Parity
        comparison_data.append({
            'metric': 'Demographic Parity Difference',
            'original': original_metrics['demographic_parity_difference'],
            'mitigated': mitigated_metrics['demographic_parity_difference'],
            'improvement': abs(original_metrics['demographic_parity_difference']) - abs(mitigated_metrics['demographic_parity_difference'])
        })
        
        comparison_data.append({
            'metric': 'Demographic Parity Ratio',
            'original': original_metrics['demographic_parity_ratio'],
            'mitigated': mitigated_metrics['demographic_parity_ratio'],
            'improvement': abs(1 - original_metrics['demographic_parity_ratio']) - abs(1 - mitigated_metrics['demographic_parity_ratio'])
        })
        
        # Equalized Odds
        comparison_data.append({
            'metric': 'Equalized Odds Difference',
            'original': original_metrics['equalized_odds_difference'],
            'mitigated': mitigated_metrics['equalized_odds_difference'],
            'improvement': abs(original_metrics['equalized_odds_difference']) - abs(mitigated_metrics['equalized_odds_difference'])
        })
        
        comparison_data.append({
            'metric': 'Equalized Odds Ratio',
            'original': original_metrics['equalized_odds_ratio'],
            'mitigated': mitigated_metrics['equalized_odds_ratio'],
            'improvement': abs(1 - original_metrics['equalized_odds_ratio']) - abs(1 - mitigated_metrics['equalized_odds_ratio'])
        })
        
        comparison_df = pd.DataFrame(comparison_data)
        return comparison_df
    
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
    Main function to run fairness analysis.
    """
    print("Starting fairness analysis...")
    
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
    analyzer = FairnessAnalyzer(model, X_train, X_test, y_train, y_test, sensitive_features)
    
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
    
    # Apply bias mitigation for each sensitive feature
    mitigated_models = {}
    mitigated_metrics = {}
    
    for feature in sensitive_features:
        if feature in X_test.columns:
            print(f"\nApplying bias mitigation for {feature}...")
            mitigated_model, mitigated_pred, mitigated_met = analyzer.mitigate_bias(feature)
            
            mitigated_models[feature] = mitigated_model
            mitigated_metrics[feature] = mitigated_met
            
            # Compare models
            comparison_df = analyzer.compare_models(feature, mitigated_model, mitigated_pred, mitigated_met)
            print(f"\nComparison for {feature}:")
            print(comparison_df)
    
    # Save results
    analyzer.save_fairness_analysis('models/fairness_analysis.pkl')
    
    # Save mitigated models
    with open('models/mitigated_models.pkl', 'wb') as f:
        pickle.dump(mitigated_models, f)
    
    with open('models/mitigated_metrics.pkl', 'wb') as f:
        pickle.dump(mitigated_metrics, f)
    
    print("\nFairness analysis completed successfully!")
    
    return analyzer, mitigated_models, mitigated_metrics


if __name__ == "__main__":
    main()
