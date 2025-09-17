# Responsible AI for Predicting Diabetic Patient Readmission

This project builds an interactive, fair, and transparent machine learning application to predict whether a diabetic patient will be readmitted to the hospital within 30 days, with a focus on explainability and bias mitigation.

## Project Structure

```
├── data/
│   └── diabetic_data.csv          # Original dataset
├── notebooks/
│   ├── 01_data_exploration.ipynb  # Data exploration and preprocessing
│   ├── 02_model_training.ipynb    # Model training and evaluation
│   └── 03_fairness_analysis.ipynb # Bias audit and mitigation
├── src/
│   ├── data_preprocessing.py      # Data cleaning and feature engineering
│   ├── model_training.py          # Model training utilities
│   ├── explainability.py          # SHAP integration
│   ├── fairness_analysis.py       # Fairlearn integration
│   └── dashboard.py               # Streamlit dashboard
├── models/
│   ├── baseline_model.pkl         # Baseline XGBoost model
│   └── fair_model.pkl             # Bias-mitigated model
├── requirements.txt               # Python dependencies
└── README.md                      # This file
```

## Installation

1. Clone the repository
2. Install dependencies: `pip install -r requirements.txt`
3. Download the diabetic_data.csv dataset and place it in the `data/` directory

## Usage

### Run the Interactive Dashboard
```bash
streamlit run src/dashboard.py
```

### Run Individual Components
```python
# Data preprocessing
python src/data_preprocessing.py

# Model training
python src/model_training.py

# Fairness analysis
python src/fairness_analysis.py
```

## Features

- **Predictive Modeling**: XGBoost model for readmission prediction
- **Explainability**: SHAP integration for model interpretability
- **Bias Audit**: Fairlearn integration for fairness analysis
- **Interactive Dashboard**: Streamlit-based web application
- **Bias Mitigation**: Fairlearn algorithms for reducing demographic bias

## Project Phases

1. **Sprint 1**: Data cleaning and baseline model
2. **Sprint 2**: XAI explainer dashboard
3. **Sprint 3**: Bias audit and analysis
4. **Sprint 4**: Bias mitigation and finalization
