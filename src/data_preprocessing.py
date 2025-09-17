"""
Data preprocessing module for diabetic patient readmission prediction.
Handles data cleaning, feature engineering, and preparation for modeling.
"""

import pandas as pd
import numpy as np
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.model_selection import train_test_split
import warnings
warnings.filterwarnings('ignore')


def load_and_explore_data(file_path):
    """
    Load the diabetic dataset and perform initial exploration.
    
    Args:
        file_path (str): Path to the diabetic_data.csv file
        
    Returns:
        pd.DataFrame: Loaded dataset
    """
    print("Loading dataset...")
    df = pd.read_csv(file_path)
    
    print(f"Dataset shape: {df.shape}")
    print(f"Columns: {list(df.columns)}")
    print(f"\nData types:")
    print(df.dtypes.value_counts())
    print(f"\nMissing values:")
    missing_data = df.isnull().sum()
    print(missing_data[missing_data > 0])
    print(f"\n'?' values (missing data):")
    question_marks = (df == '?').sum()
    print(question_marks[question_marks > 0])
    
    return df


def create_binary_target(df):
    """
    Create binary target variable for readmission prediction.
    
    Args:
        df (pd.DataFrame): Input dataset
        
    Returns:
        pd.DataFrame: Dataset with binary target variable
    """
    print("Creating binary target variable...")
    
    # Create binary target variable
    df['readmitted_binary'] = df['readmitted'].map({
        '<30': 1,  # Readmitted within 30 days (positive class)
        '>30': 0,  # Readmitted after 30 days (negative class)
        'NO': 0    # No readmission (negative class)
    })
    
    print(f"Binary target distribution:")
    print(df['readmitted_binary'].value_counts(normalize=True))
    
    return df


def categorize_icd9(code):
    """
    Categorize ICD-9 codes into broader categories.
    
    Args:
        code: ICD-9 code (string or numeric)
        
    Returns:
        str: Categorized diagnosis
    """
    if pd.isna(code) or code == '?':
        return 'Unknown'
    
    try:
        code_num = float(code)
        if code_num >= 250 and code_num < 251:
            return 'Diabetes'
        elif code_num >= 390 and code_num < 460:
            return 'Circulatory'
        elif code_num >= 460 and code_num < 520:
            return 'Respiratory'
        elif code_num >= 520 and code_num < 580:
            return 'Digestive'
        elif code_num >= 580 and code_num < 630:
            return 'Genitourinary'
        elif code_num >= 630 and code_num < 680:
            return 'Pregnancy'
        elif code_num >= 680 and code_num < 710:
            return 'Skin'
        elif code_num >= 710 and code_num < 740:
            return 'Musculoskeletal'
        elif code_num >= 740 and code_num < 760:
            return 'Congenital'
        elif code_num >= 760 and code_num < 780:
            return 'Perinatal'
        elif code_num >= 780 and code_num < 800:
            return 'Symptoms'
        elif code_num >= 800 and code_num < 1000:
            return 'Injury'
        else:
            return 'Other'
    except:
        return 'Unknown'


def preprocess_data(df):
    """
    Perform comprehensive data preprocessing.
    
    Args:
        df (pd.DataFrame): Input dataset
        
    Returns:
        tuple: (processed_features, target, sensitive_features)
    """
    print("Starting data preprocessing...")
    
    # Create a copy for preprocessing
    df_processed = df.copy()
    
    # 1. Drop identifier columns
    df_processed = df_processed.drop(['encounter_id', 'patient_nbr'], axis=1)
    print("Dropped identifier columns: encounter_id, patient_nbr")
    
    # 2. Drop weight column (too many missing values)
    df_processed = df_processed.drop('weight', axis=1)
    print("Dropped weight column due to excessive missing values")
    
    # 3. Handle missing values in sensitive features
    sensitive_features = ['race', 'gender', 'age']
    print("\nHandling missing values in sensitive features:")
    
    for feature in sensitive_features:
        missing_count = (df_processed[feature] == '?').sum()
        print(f"{feature}: {missing_count} missing values")
        
        if missing_count > 0:
            # Replace '?' with 'Unknown' for categorical features
            df_processed[feature] = df_processed[feature].replace('?', 'Unknown')
            print(f"  -> Replaced '?' with 'Unknown'")
    
    # 4. Handle diagnosis columns (ICD-9 codes)
    diagnosis_columns = ['diag_1', 'diag_2', 'diag_3']
    print("\nCategorizing ICD-9 diagnosis codes...")
    
    for col in diagnosis_columns:
        df_processed[f'{col}_category'] = df_processed[col].apply(categorize_icd9)
        df_processed = df_processed.drop(col, axis=1)
    
    # 5. Handle other missing values
    print("\nHandling remaining missing values...")
    
    # Replace '?' with 'Unknown' for other categorical columns
    categorical_columns = df_processed.select_dtypes(include=['object']).columns
    for col in categorical_columns:
        if col != 'readmitted':  # Skip target column
            df_processed[col] = df_processed[col].replace('?', 'Unknown')
    
    # 6. Separate features and target
    target = df_processed['readmitted_binary']
    features = df_processed.drop(['readmitted', 'readmitted_binary'], axis=1)
    
    print(f"\nProcessed dataset shape: {features.shape}")
    print(f"Target distribution: {target.value_counts(normalize=True).to_dict()}")
    
    # 7. Identify column types
    categorical_columns = features.select_dtypes(include=['object']).columns.tolist()
    numerical_columns = features.select_dtypes(include=['int64', 'float64']).columns.tolist()
    
    print(f"\nCategorical columns ({len(categorical_columns)}): {categorical_columns}")
    print(f"Numerical columns ({len(numerical_columns)}): {numerical_columns}")
    
    return features, target, sensitive_features


def encode_categorical_features(features, categorical_columns):
    """
    Encode categorical features using label encoding.
    
    Args:
        features (pd.DataFrame): Feature dataframe
        categorical_columns (list): List of categorical column names
        
    Returns:
        tuple: (encoded_features, label_encoders)
    """
    print("Encoding categorical features...")
    
    encoded_features = features.copy()
    label_encoders = {}
    
    for col in categorical_columns:
        if col in features.columns:
            le = LabelEncoder()
            encoded_features[col] = le.fit_transform(features[col].astype(str))
            label_encoders[col] = le
            print(f"Encoded {col}: {len(le.classes_)} unique values")
    
    return encoded_features, label_encoders


def prepare_model_data(features, target, test_size=0.2, random_state=42):
    """
    Prepare data for model training with train-test split.
    
    Args:
        features (pd.DataFrame): Feature dataframe
        target (pd.Series): Target variable
        test_size (float): Test set size
        random_state (int): Random state for reproducibility
        
    Returns:
        tuple: (X_train, X_test, y_train, y_test)
    """
    print(f"Preparing model data with test_size={test_size}...")
    
    X_train, X_test, y_train, y_test = train_test_split(
        features, target, test_size=test_size, random_state=random_state, stratify=target
    )
    
    print(f"Training set shape: {X_train.shape}")
    print(f"Test set shape: {X_test.shape}")
    print(f"Training target distribution: {y_train.value_counts(normalize=True).to_dict()}")
    print(f"Test target distribution: {y_test.value_counts(normalize=True).to_dict()}")
    
    return X_train, X_test, y_train, y_test


def main():
    """
    Main function to run data preprocessing pipeline.
    """
    # Load data
    df = load_and_explore_data('data/diabetic_data.csv')
    
    # Create binary target
    df = create_binary_target(df)
    
    # Preprocess data
    features, target, sensitive_features = preprocess_data(df)
    
    # Encode categorical features
    categorical_columns = features.select_dtypes(include=['object']).columns.tolist()
    encoded_features, label_encoders = encode_categorical_features(features, categorical_columns)
    
    # Prepare model data
    X_train, X_test, y_train, y_test = prepare_model_data(encoded_features, target)
    
    # Save processed data
    print("\nSaving processed data...")
    encoded_features.to_csv('data/processed_features.csv', index=False)
    target.to_csv('data/processed_target.csv', index=False)
    X_train.to_csv('data/X_train.csv', index=False)
    X_test.to_csv('data/X_test.csv', index=False)
    y_train.to_csv('data/y_train.csv', index=False)
    y_test.to_csv('data/y_test.csv', index=False)
    
    # Save sensitive features info
    sensitive_info = {
        'sensitive_features': sensitive_features,
        'label_encoders': label_encoders
    }
    
    import pickle
    with open('data/sensitive_features_info.pkl', 'wb') as f:
        pickle.dump(sensitive_info, f)
    
    print("Data preprocessing completed successfully!")
    print(f"Final processed features shape: {encoded_features.shape}")
    print(f"Target distribution: {target.value_counts(normalize=True).to_dict()}")
    
    return encoded_features, target, sensitive_features, label_encoders


if __name__ == "__main__":
    main()
