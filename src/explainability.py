"""
Explainability module for diabetic patient readmission prediction.
Integrates SHAP for model interpretability and explainability.
"""

import pandas as pd
import numpy as np
import pickle
import joblib
import shap
import matplotlib.pyplot as plt
import seaborn as sns
import plotly.graph_objects as go
import plotly.express as px
from plotly.subplots import make_subplots
import warnings
warnings.filterwarnings('ignore')


class ModelExplainer:
    """
    Class for model explainability using SHAP.
    """
    
    def __init__(self, model, X_train, X_test, feature_names):
        """
        Initialize the ModelExplainer.
        
        Args:
            model: Trained model
            X_train: Training features
            X_test: Test features
            feature_names: List of feature names
        """
        self.model = model
        self.X_train = X_train
        self.X_test = X_test
        self.feature_names = feature_names
        
        # Initialize SHAP explainer
        print("Initializing SHAP explainer...")
        self.explainer = shap.TreeExplainer(model)
        self.shap_values = None
        self.shap_values_test = None
        
    def compute_shap_values(self):
        """
        Compute SHAP values for training and test sets.
        """
        print("Computing SHAP values...")
        
        # Compute SHAP values for training set (for global analysis)
        self.shap_values = self.explainer.shap_values(self.X_train)
        
        # Compute SHAP values for test set (for individual predictions)
        self.shap_values_test = self.explainer.shap_values(self.X_test)
        
        print(f"SHAP values computed for {len(self.X_train)} training samples")
        print(f"SHAP values computed for {len(self.X_test)} test samples")
        
    def get_global_feature_importance(self, top_n=20):
        """
        Get global feature importance from SHAP values.
        
        Args:
            top_n: Number of top features to return
            
        Returns:
            pd.DataFrame: Feature importance dataframe
        """
        if self.shap_values is None:
            self.compute_shap_values()
        
        # Calculate mean absolute SHAP values
        feature_importance = np.abs(self.shap_values).mean(axis=0)
        
        # Create dataframe
        importance_df = pd.DataFrame({
            'feature': self.feature_names,
            'importance': feature_importance
        }).sort_values('importance', ascending=False)
        
        return importance_df.head(top_n)
    
    def plot_global_feature_importance(self, top_n=20, save_path=None):
        """
        Plot global feature importance.
        
        Args:
            top_n: Number of top features to plot
            save_path: Path to save the plot
        """
        importance_df = self.get_global_feature_importance(top_n)
        
        plt.figure(figsize=(10, 8))
        sns.barplot(data=importance_df, x='importance', y='feature', palette='viridis')
        plt.title(f'Global Feature Importance (Top {top_n})', fontsize=16)
        plt.xlabel('Mean |SHAP Value|', fontsize=12)
        plt.ylabel('Features', fontsize=12)
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
        plt.show()
        
        return importance_df
    
    def plot_shap_summary(self, max_display=20, save_path=None):
        """
        Plot SHAP summary plot.
        
        Args:
            max_display: Maximum number of features to display
            save_path: Path to save the plot
        """
        if self.shap_values is None:
            self.compute_shap_values()
        
        plt.figure(figsize=(10, 8))
        shap.summary_plot(
            self.shap_values, 
            self.X_train, 
            feature_names=self.feature_names,
            max_display=max_display
        )
        plt.title('SHAP Summary Plot', fontsize=16)
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
        plt.show()
    
    def plot_shap_waterfall(self, instance_idx, save_path=None):
        """
        Plot SHAP waterfall plot for a specific instance.
        
        Args:
            instance_idx: Index of the instance to explain
            save_path: Path to save the plot
        """
        if self.shap_values_test is None:
            self.compute_shap_values()
        
        # Get the instance and its SHAP values
        instance = self.X_test.iloc[instance_idx]
        shap_values_instance = self.shap_values_test[instance_idx]
        
        # Create waterfall plot
        plt.figure(figsize=(12, 8))
        # Create explanation object for waterfall plot
        explanation = shap.Explanation(
            values=shap_values_instance,
            base_values=self.explainer.expected_value,
            data=instance.values,
            feature_names=self.feature_names
        )
        shap.waterfall_plot(explanation)
        plt.title(f'SHAP Waterfall Plot - Instance {instance_idx}', fontsize=16)
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
        plt.show()
    
    def plot_shap_force(self, instance_idx, save_path=None):
        """
        Plot SHAP force plot for a specific instance.
        
        Args:
            instance_idx: Index of the instance to explain
            save_path: Path to save the plot
        """
        if self.shap_values_test is None:
            self.compute_shap_values()
        
        # Get the instance and its SHAP values
        instance = self.X_test.iloc[instance_idx]
        shap_values_instance = self.shap_values_test[instance_idx]
        
        # Create force plot
        shap.force_plot(
            self.explainer.expected_value,
            shap_values_instance,
            instance,
            matplotlib=True
        )
        plt.title(f'SHAP Force Plot - Instance {instance_idx}', fontsize=16)
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
        plt.show()
    
    def get_instance_explanation(self, instance_idx):
        """
        Get detailed explanation for a specific instance.
        
        Args:
            instance_idx: Index of the instance to explain
            
        Returns:
            dict: Explanation details
        """
        if self.shap_values_test is None:
            self.compute_shap_values()
        
        # Get the instance and its SHAP values
        instance = self.X_test.iloc[instance_idx]
        shap_values_instance = self.shap_values_test[instance_idx]
        
        # Get prediction
        prediction = self.model.predict([instance])[0]
        prediction_proba = self.model.predict_proba([instance])[0]
        
        # Create explanation dataframe
        explanation_df = pd.DataFrame({
            'feature': self.feature_names,
            'value': instance.values,
            'shap_value': shap_values_instance
        }).sort_values('shap_value', key=abs, ascending=False)
        
        # Get top contributing features
        top_positive = explanation_df[explanation_df['shap_value'] > 0].head(5)
        top_negative = explanation_df[explanation_df['shap_value'] < 0].head(5)
        
        explanation = {
            'instance_idx': instance_idx,
            'prediction': prediction,
            'prediction_proba': prediction_proba,
            'expected_value': self.explainer.expected_value,
            'top_positive_features': top_positive.to_dict('records'),
            'top_negative_features': top_negative.to_dict('records'),
            'explanation_df': explanation_df
        }
        
        return explanation
    
    def create_interactive_dashboard_data(self):
        """
        Create data for interactive dashboard.
        
        Returns:
            dict: Dashboard data
        """
        if self.shap_values is None:
            self.compute_shap_values()
        
        # Global feature importance
        global_importance = self.get_global_feature_importance(20)
        
        # Sample instances for individual explanations
        sample_indices = np.random.choice(len(self.X_test), min(10, len(self.X_test)), replace=False)
        sample_explanations = []
        
        for idx in sample_indices:
            explanation = self.get_instance_explanation(idx)
            sample_explanations.append(explanation)
        
        dashboard_data = {
            'global_importance': global_importance.to_dict('records'),
            'sample_explanations': sample_explanations,
            'feature_names': self.feature_names,
            'expected_value': self.explainer.expected_value
        }
        
        return dashboard_data
    
    def save_explainer(self, save_path):
        """
        Save the explainer object.
        
        Args:
            save_path: Path to save the explainer
        """
        explainer_data = {
            'explainer': self.explainer,
            'shap_values': self.shap_values,
            'shap_values_test': self.shap_values_test,
            'feature_names': self.feature_names,
            'X_train': self.X_train,
            'X_test': self.X_test
        }
        
        with open(save_path, 'wb') as f:
            pickle.dump(explainer_data, f)
        
        print(f"Explainer saved to {save_path}")
    
    def load_explainer(self, load_path):
        """
        Load a saved explainer object.
        
        Args:
            load_path: Path to load the explainer from
        """
        with open(load_path, 'rb') as f:
            explainer_data = pickle.load(f)
        
        self.explainer = explainer_data['explainer']
        self.shap_values = explainer_data['shap_values']
        self.shap_values_test = explainer_data['shap_values_test']
        self.feature_names = explainer_data['feature_names']
        self.X_train = explainer_data['X_train']
        self.X_test = explainer_data['X_test']
        
        print(f"Explainer loaded from {load_path}")


def main():
    """
    Main function to run explainability analysis.
    """
    print("Starting explainability analysis...")
    
    # Load model and data
    model = joblib.load('models/baseline_model.pkl')
    X_train = pd.read_csv('data/X_train.csv')
    X_test = pd.read_csv('data/X_test.csv')
    
    # Get feature names
    feature_names = X_train.columns.tolist()
    
    # Initialize explainer
    explainer = ModelExplainer(model, X_train, X_test, feature_names)
    
    # Compute SHAP values
    explainer.compute_shap_values()
    
    # Create global plots
    print("\nCreating global feature importance plot...")
    importance_df = explainer.plot_global_feature_importance(
        top_n=20, 
        save_path='models/global_feature_importance.png'
    )
    
    print("\nCreating SHAP summary plot...")
    explainer.plot_shap_summary(
        max_display=20, 
        save_path='models/shap_summary.png'
    )
    
    # Create individual explanations
    print("\nCreating individual explanations...")
    for i in range(min(3, len(X_test))):
        print(f"Creating explanation for instance {i}...")
        explainer.plot_shap_waterfall(
            i, 
            save_path=f'models/waterfall_instance_{i}.png'
        )
        explainer.plot_shap_force(
            i, 
            save_path=f'models/force_instance_{i}.png'
        )
    
    # Create dashboard data
    print("\nCreating dashboard data...")
    dashboard_data = explainer.create_interactive_dashboard_data()
    
    # Save explainer and dashboard data
    explainer.save_explainer('models/model_explainer.pkl')
    
    with open('models/dashboard_data.pkl', 'wb') as f:
        pickle.dump(dashboard_data, f)
    
    print("\nExplainability analysis completed successfully!")
    print(f"Top 5 most important features:")
    print(importance_df.head())
    
    return explainer, dashboard_data


if __name__ == "__main__":
    main()
