"""
Model training module for diabetic patient readmission prediction.
Includes baseline XGBoost model training and evaluation.
"""

import pandas as pd
import numpy as np
import pickle
import joblib
from sklearn.metrics import (
    classification_report, confusion_matrix, roc_auc_score, 
    accuracy_score, precision_score, recall_score, f1_score,
    roc_curve, precision_recall_curve
)
from sklearn.model_selection import cross_val_score, StratifiedKFold
import xgboost as xgb
import matplotlib.pyplot as plt
import seaborn as sns
import warnings
warnings.filterwarnings('ignore')


def load_processed_data():
    """
    Load processed training and test data.
    
    Returns:
        tuple: (X_train, X_test, y_train, y_test)
    """
    print("Loading processed data...")
    
    X_train = pd.read_csv('data/X_train.csv')
    X_test = pd.read_csv('data/X_test.csv')
    y_train = pd.read_csv('data/y_train.csv').squeeze()
    y_test = pd.read_csv('data/y_test.csv').squeeze()
    
    print(f"Training set shape: {X_train.shape}")
    print(f"Test set shape: {X_test.shape}")
    print(f"Training target distribution: {y_train.value_counts(normalize=True).to_dict()}")
    print(f"Test target distribution: {y_test.value_counts(normalize=True).to_dict()}")
    
    return X_train, X_test, y_train, y_test


def train_baseline_model(X_train, y_train, X_test, y_test):
    """
    Train baseline XGBoost model.
    
    Args:
        X_train, y_train: Training data
        X_test, y_test: Test data
        
    Returns:
        tuple: (model, predictions, probabilities)
    """
    print("Training baseline XGBoost model...")
    
    # XGBoost parameters
    params = {
        'objective': 'binary:logistic',
        'eval_metric': 'auc',
        'max_depth': 6,
        'learning_rate': 0.1,
        'n_estimators': 100,
        'subsample': 0.8,
        'colsample_bytree': 0.8,
        'random_state': 42,
        'n_jobs': -1
    }
    
    # Train model
    model = xgb.XGBClassifier(**params)
    model.fit(X_train, y_train)
    
    # Make predictions
    y_pred = model.predict(X_test)
    y_pred_proba = model.predict_proba(X_test)[:, 1]
    
    print("Baseline model training completed!")
    
    return model, y_pred, y_pred_proba


def evaluate_model(y_true, y_pred, y_pred_proba, model_name="Model"):
    """
    Evaluate model performance with comprehensive metrics.
    
    Args:
        y_true: True labels
        y_pred: Predicted labels
        y_pred_proba: Predicted probabilities
        model_name: Name of the model for display
        
    Returns:
        dict: Dictionary of evaluation metrics
    """
    print(f"\n{model_name} Evaluation Results:")
    print("=" * 50)
    
    # Basic metrics
    accuracy = accuracy_score(y_true, y_pred)
    precision = precision_score(y_true, y_pred)
    recall = recall_score(y_true, y_pred)
    f1 = f1_score(y_true, y_pred)
    auc = roc_auc_score(y_true, y_pred_proba)
    
    print(f"Accuracy: {accuracy:.4f}")
    print(f"Precision: {precision:.4f}")
    print(f"Recall: {recall:.4f}")
    print(f"F1-Score: {f1:.4f}")
    print(f"AUC-ROC: {auc:.4f}")
    
    # Classification report
    print(f"\nClassification Report:")
    print(classification_report(y_true, y_pred))
    
    # Confusion matrix
    cm = confusion_matrix(y_true, y_pred)
    print(f"\nConfusion Matrix:")
    print(cm)
    
    # Store metrics
    metrics = {
        'accuracy': accuracy,
        'precision': precision,
        'recall': recall,
        'f1_score': f1,
        'auc_roc': auc,
        'confusion_matrix': cm
    }
    
    return metrics


def plot_model_evaluation(y_true, y_pred, y_pred_proba, model_name="Model"):
    """
    Create evaluation plots for the model.
    
    Args:
        y_true: True labels
        y_pred: Predicted labels
        y_pred_proba: Predicted probabilities
        model_name: Name of the model for display
    """
    fig, axes = plt.subplots(2, 2, figsize=(15, 12))
    fig.suptitle(f'{model_name} Evaluation Plots', fontsize=16)
    
    # Confusion Matrix
    cm = confusion_matrix(y_true, y_pred)
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', ax=axes[0, 0])
    axes[0, 0].set_title('Confusion Matrix')
    axes[0, 0].set_xlabel('Predicted')
    axes[0, 0].set_ylabel('Actual')
    
    # ROC Curve
    fpr, tpr, _ = roc_curve(y_true, y_pred_proba)
    auc_score = roc_auc_score(y_true, y_pred_proba)
    axes[0, 1].plot(fpr, tpr, label=f'ROC Curve (AUC = {auc_score:.3f})')
    axes[0, 1].plot([0, 1], [0, 1], 'k--', label='Random Classifier')
    axes[0, 1].set_xlabel('False Positive Rate')
    axes[0, 1].set_ylabel('True Positive Rate')
    axes[0, 1].set_title('ROC Curve')
    axes[0, 1].legend()
    
    # Precision-Recall Curve
    precision, recall, _ = precision_recall_curve(y_true, y_pred_proba)
    axes[1, 0].plot(recall, precision, label='Precision-Recall Curve')
    axes[1, 0].set_xlabel('Recall')
    axes[1, 0].set_ylabel('Precision')
    axes[1, 0].set_title('Precision-Recall Curve')
    axes[1, 0].legend()
    
    # Feature Importance
    # This will be updated when we have the actual model
    axes[1, 1].text(0.5, 0.5, 'Feature Importance\n(Will be updated with SHAP)', 
                    ha='center', va='center', transform=axes[1, 1].transAxes)
    axes[1, 1].set_title('Feature Importance')
    
    plt.tight_layout()
    plt.savefig(f'models/{model_name.lower().replace(" ", "_")}_evaluation.png', dpi=300, bbox_inches='tight')
    plt.show()


def cross_validate_model(X, y, model, cv_folds=5):
    """
    Perform cross-validation on the model.
    
    Args:
        X: Features
        y: Target
        model: Trained model
        cv_folds: Number of CV folds
        
    Returns:
        dict: Cross-validation results
    """
    print(f"Performing {cv_folds}-fold cross-validation...")
    
    cv = StratifiedKFold(n_splits=cv_folds, shuffle=True, random_state=42)
    
    # Cross-validation scores
    cv_scores = cross_val_score(model, X, y, cv=cv, scoring='roc_auc')
    
    print(f"Cross-validation AUC scores: {cv_scores}")
    print(f"Mean CV AUC: {cv_scores.mean():.4f} (+/- {cv_scores.std() * 2:.4f})")
    
    return {
        'cv_scores': cv_scores,
        'mean_cv_score': cv_scores.mean(),
        'std_cv_score': cv_scores.std()
    }


def save_model(model, model_name="baseline_model"):
    """
    Save the trained model.
    
    Args:
        model: Trained model
        model_name: Name for the saved model
    """
    model_path = f'models/{model_name}.pkl'
    joblib.dump(model, model_path)
    print(f"Model saved to {model_path}")


def load_model(model_name="baseline_model"):
    """
    Load a saved model.
    
    Args:
        model_name: Name of the model to load
        
    Returns:
        Loaded model
    """
    model_path = f'models/{model_name}.pkl'
    model = joblib.load(model_path)
    print(f"Model loaded from {model_path}")
    return model


def main():
    """
    Main function to run model training pipeline.
    """
    print("Starting model training pipeline...")
    
    # Load processed data
    X_train, X_test, y_train, y_test = load_processed_data()
    
    # Train baseline model
    model, y_pred, y_pred_proba = train_baseline_model(X_train, y_train, X_test, y_test)
    
    # Evaluate model
    metrics = evaluate_model(y_test, y_pred, y_pred_proba, "Baseline XGBoost")
    
    # Create evaluation plots
    plot_model_evaluation(y_test, y_pred, y_pred_proba, "Baseline XGBoost")
    
    # Cross-validation
    cv_results = cross_validate_model(X_train, y_train, model)
    
    # Save model
    save_model(model, "baseline_model")
    
    # Save evaluation results
    results = {
        'metrics': metrics,
        'cv_results': cv_results,
        'feature_names': X_train.columns.tolist()
    }
    
    with open('models/baseline_model_results.pkl', 'wb') as f:
        pickle.dump(results, f)
    
    print("\nModel training pipeline completed successfully!")
    print(f"Final model performance:")
    print(f"  - Accuracy: {metrics['accuracy']:.4f}")
    print(f"  - AUC-ROC: {metrics['auc_roc']:.4f}")
    print(f"  - F1-Score: {metrics['f1_score']:.4f}")
    
    return model, metrics, cv_results


if __name__ == "__main__":
    main()
