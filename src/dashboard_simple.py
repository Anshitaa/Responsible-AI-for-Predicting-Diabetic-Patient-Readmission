"""
Simplified interactive Streamlit dashboard for diabetic patient readmission prediction.
Provides model overview and fairness analysis without complex SHAP integration.
"""

import streamlit as st
import pandas as pd
import numpy as np
import pickle
import joblib
import plotly.graph_objects as go
import plotly.express as px
from plotly.subplots import make_subplots
import matplotlib.pyplot as plt
import seaborn as sns
import warnings
warnings.filterwarnings('ignore')

# Page configuration
st.set_page_config(
    page_title="Diabetic Patient Readmission Prediction",
    page_icon="🏥",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS
st.markdown("""
<style>
    .main-header {
        font-size: 2.5rem;
        color: #1f77b4;
        text-align: center;
        margin-bottom: 2rem;
    }
    .metric-card {
        background-color: #f0f2f6;
        padding: 1rem;
        border-radius: 0.5rem;
        border-left: 4px solid #1f77b4;
    }
    .fairness-metric {
        background-color: #fff2cc;
        padding: 0.5rem;
        border-radius: 0.25rem;
        margin: 0.25rem 0;
    }
</style>
""", unsafe_allow_html=True)

@st.cache_data
def load_data():
    """Load all necessary data and models."""
    try:
        # Load models
        baseline_model = joblib.load('models/baseline_model.pkl')
        
        # Load data
        X_train = pd.read_csv('data/X_train.csv')
        X_test = pd.read_csv('data/X_test.csv')
        y_train = pd.read_csv('data/y_train.csv').squeeze()
        y_test = pd.read_csv('data/y_test.csv').squeeze()
        
        # Load fairness analysis
        with open('models/fairness_analysis.pkl', 'rb') as f:
            fairness_data = pickle.load(f)
        
        return {
            'baseline_model': baseline_model,
            'X_train': X_train,
            'X_test': X_test,
            'y_train': y_train,
            'y_test': y_test,
            'fairness_data': fairness_data
        }
    except FileNotFoundError as e:
        st.error(f"Required files not found: {e}")
        st.info("Please run the data preprocessing, model training, and fairness analysis scripts first.")
        return None

def create_overview_page(data):
    """Create the overview page."""
    st.markdown('<h1 class="main-header">🏥 Diabetic Patient Readmission Prediction</h1>', unsafe_allow_html=True)
    
    # Model performance metrics
    st.header("📊 Model Performance Overview")
    
    # Get predictions
    y_pred = data['baseline_model'].predict(data['X_test'])
    y_pred_proba = data['baseline_model'].predict_proba(data['X_test'])[:, 1]
    
    # Calculate metrics
    from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score
    
    accuracy = accuracy_score(data['y_test'], y_pred)
    precision = precision_score(data['y_test'], y_pred)
    recall = recall_score(data['y_test'], y_pred)
    f1 = f1_score(data['y_test'], y_pred)
    auc = roc_auc_score(data['y_test'], y_pred_proba)
    
    # Display metrics in columns
    col1, col2, col3, col4, col5 = st.columns(5)
    
    with col1:
        st.metric("Accuracy", f"{accuracy:.3f}")
    with col2:
        st.metric("Precision", f"{precision:.3f}")
    with col3:
        st.metric("Recall", f"{recall:.3f}")
    with col4:
        st.metric("F1-Score", f"{f1:.3f}")
    with col5:
        st.metric("AUC-ROC", f"{auc:.3f}")
    
    # Dataset information
    st.header("📈 Dataset Information")
    
    col1, col2 = st.columns(2)
    
    with col1:
        st.subheader("Training Set")
        st.write(f"**Samples:** {len(data['X_train']):,}")
        st.write(f"**Features:** {len(data['X_train'].columns)}")
        st.write(f"**Positive Class:** {data['y_train'].sum():,} ({data['y_train'].mean():.1%})")
    
    with col2:
        st.subheader("Test Set")
        st.write(f"**Samples:** {len(data['X_test']):,}")
        st.write(f"**Features:** {len(data['X_test'].columns)}")
        st.write(f"**Positive Class:** {data['y_test'].sum():,} ({data['y_test'].mean():.1%})")
    
    # Feature importance (using model's built-in feature importance)
    st.header("🔍 Feature Importance")
    
    # Get feature importance from the model
    feature_importance = data['baseline_model'].feature_importances_
    feature_names = data['X_train'].columns.tolist()
    
    # Create importance dataframe
    importance_df = pd.DataFrame({
        'feature': feature_names,
        'importance': feature_importance
    }).sort_values('importance', ascending=False).head(20)
    
    # Plot feature importance
    fig = px.bar(
        importance_df, 
        x='importance', 
        y='feature',
        orientation='h',
        title='Top 20 Most Important Features',
        labels={'importance': 'Feature Importance', 'feature': 'Features'}
    )
    fig.update_layout(height=600, yaxis={'categoryorder': 'total ascending'})
    st.plotly_chart(fig, use_container_width=True)
    
    # Confusion Matrix
    st.header("📊 Confusion Matrix")
    
    from sklearn.metrics import confusion_matrix
    
    cm = confusion_matrix(data['y_test'], y_pred)
    
    fig, ax = plt.subplots(figsize=(8, 6))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', ax=ax)
    ax.set_title('Confusion Matrix')
    ax.set_xlabel('Predicted')
    ax.set_ylabel('Actual')
    st.pyplot(fig)

def create_patient_explainer_page(data):
    """Create the patient explainer page."""
    st.header("👤 Individual Patient Explanation")
    
    # Patient selection
    st.subheader("Select a Patient")
    
    # Get test set indices
    test_indices = list(range(len(data['X_test'])))
    
    col1, col2 = st.columns([1, 2])
    
    with col1:
        selected_idx = st.selectbox(
            "Choose patient index:",
            options=test_indices,
            format_func=lambda x: f"Patient {x} (Index {x})"
        )
    
    with col2:
        # Show patient prediction
        patient_pred = data['baseline_model'].predict([data['X_test'].iloc[selected_idx]])[0]
        patient_proba = data['baseline_model'].predict_proba([data['X_test'].iloc[selected_idx]])[0]
        
        pred_color = "red" if patient_pred == 1 else "green"
        pred_text = "HIGH RISK" if patient_pred == 1 else "LOW RISK"
        
        st.markdown(f"""
        <div class="metric-card">
            <h3>Prediction: <span style="color: {pred_color}">{pred_text}</span></h3>
            <p><strong>Risk Score:</strong> {patient_proba[1]:.3f}</p>
            <p><strong>Confidence:</strong> {max(patient_proba):.3f}</p>
        </div>
        """, unsafe_allow_html=True)
    
    # Patient data
    st.subheader("Patient Information")
    
    patient_data = data['X_test'].iloc[selected_idx]
    
    # Display patient data in columns
    col1, col2, col3 = st.columns(3)
    
    with col1:
        st.write("**Demographics:**")
        for col in ['race', 'gender', 'age']:
            if col in patient_data.index:
                st.write(f"- {col.title()}: {patient_data[col]}")
    
    with col2:
        st.write("**Clinical Features:**")
        clinical_features = ['time_in_hospital', 'num_lab_procedures', 'num_medications', 'number_diagnoses']
        for col in clinical_features:
            if col in patient_data.index:
                st.write(f"- {col.replace('_', ' ').title()}: {patient_data[col]}")
    
    with col3:
        st.write("**Medications:**")
        med_features = [col for col in patient_data.index if any(med in col for med in ['metformin', 'insulin', 'glipizide'])]
        for col in med_features[:5]:  # Show first 5 medication features
            st.write(f"- {col.replace('_', ' ').title()}: {patient_data[col]}")
    
    # Feature importance for this patient
    st.subheader("🔍 Feature Contributions")
    
    # Get feature importance
    feature_importance = data['baseline_model'].feature_importances_
    feature_names = data['X_train'].columns.tolist()
    
    # Create explanation dataframe
    explanation_df = pd.DataFrame({
        'feature': feature_names,
        'value': patient_data.values,
        'importance': feature_importance
    }).sort_values('importance', ascending=False)
    
    # Show top contributing features
    st.write("**Top Contributing Features:**")
    
    # Show top 10 features
    top_features = explanation_df.head(10)
    
    for _, row in top_features.iterrows():
        st.write(f"• {row['feature']}: {row['value']} (importance: {row['importance']:.3f})")

def create_fairness_page(data):
    """Create the fairness analysis page."""
    st.header("⚖️ Fairness Analysis")
    
    # Fairness overview
    st.subheader("Fairness Metrics Overview")
    
    fairness_metrics = data['fairness_data']['fairness_metrics']
    sensitive_features = data['fairness_data']['sensitive_features']
    
    # Create fairness summary table
    summary_data = []
    for feature, metrics in fairness_metrics.items():
        summary_data.append({
            'Sensitive Feature': feature,
            'Demographic Parity Difference': f"{metrics['demographic_parity_difference']:.4f}",
            'Demographic Parity Ratio': f"{metrics['demographic_parity_ratio']:.4f}",
            'Equalized Odds Difference': f"{metrics['equalized_odds_difference']:.4f}",
            'Equalized Odds Ratio': f"{metrics['equalized_odds_ratio']:.4f}"
        })
    
    summary_df = pd.DataFrame(summary_data)
    st.dataframe(summary_df, use_container_width=True)
    
    # Fairness interpretation
    st.subheader("Fairness Interpretation")
    
    col1, col2 = st.columns(2)
    
    with col1:
        st.markdown("""
        **Demographic Parity:**
        - Difference: Closer to 0 is better (ideal: 0)
        - Ratio: Closer to 1 is better (ideal: 1)
        - Measures if all groups receive positive outcomes at similar rates
        """)
    
    with col2:
        st.markdown("""
        **Equalized Odds:**
        - Difference: Closer to 0 is better (ideal: 0)
        - Ratio: Closer to 1 is better (ideal: 1)
        - Measures if the model is equally accurate for all groups
        """)
    
    # Detailed fairness analysis for each sensitive feature
    st.subheader("📊 Detailed Fairness Analysis")
    
    for feature in sensitive_features:
        if feature in fairness_metrics:
            st.write(f"**{feature.title()} Analysis:**")
            
            metrics = fairness_metrics[feature]
            
            # Create visualizations
            col1, col2 = st.columns(2)
            
            with col1:
                # Selection rates
                selection_rates = metrics['selection_rates']
                groups = list(selection_rates.keys())
                rates = list(selection_rates.values())
                
                fig = px.bar(
                    x=groups, 
                    y=rates,
                    title=f'Selection Rates by {feature.title()}',
                    labels={'x': feature.title(), 'y': 'Selection Rate'}
                )
                st.plotly_chart(fig, use_container_width=True)
            
            with col2:
                # Accuracy by group
                accuracy_by_group = metrics['accuracy_by_group']
                groups = list(accuracy_by_group.keys())
                accuracies = list(accuracy_by_group.values())
                
                fig = px.bar(
                    x=groups, 
                    y=accuracies,
                    title=f'Accuracy by {feature.title()}',
                    labels={'x': feature.title(), 'y': 'Accuracy'}
                )
                st.plotly_chart(fig, use_container_width=True)
    
    # Fairness recommendations
    st.subheader("💡 Fairness Recommendations")
    
    st.markdown("""
    **Based on the analysis:**
    
    1. **Monitor Performance**: Regularly audit model performance across different demographic groups
    2. **Data Collection**: Ensure representative data collection across all groups
    3. **Feature Engineering**: Consider removing or transforming features that may introduce bias
    4. **Regular Retraining**: Update models with new data to maintain fairness
    5. **Transparency**: Document and communicate fairness metrics to stakeholders
    """)

def main():
    """Main dashboard function."""
    # Load data
    data = load_data()
    
    if data is None:
        st.stop()
    
    # Sidebar navigation
    st.sidebar.title("Navigation")
    page = st.sidebar.selectbox(
        "Choose a page:",
        ["Overview", "Patient Explainer", "Fairness Analysis"]
    )
    
    # Display selected page
    if page == "Overview":
        create_overview_page(data)
    elif page == "Patient Explainer":
        create_patient_explainer_page(data)
    elif page == "Fairness Analysis":
        create_fairness_page(data)
    
    # Footer
    st.sidebar.markdown("---")
    st.sidebar.markdown("**Responsible AI Dashboard**")
    st.sidebar.markdown("Built with Streamlit and Fairlearn")

if __name__ == "__main__":
    main()
