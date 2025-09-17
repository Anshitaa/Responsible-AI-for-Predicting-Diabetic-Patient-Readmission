"""
Script to create sample data for testing the pipeline.
This creates a synthetic dataset similar to the diabetic_data.csv structure.
"""

import pandas as pd
import numpy as np
from pathlib import Path

def create_sample_data():
    """Create a sample dataset similar to diabetic_data.csv."""
    print("Creating sample diabetic patient data...")
    
    # Set random seed for reproducibility
    np.random.seed(42)
    
    # Number of samples
    n_samples = 1000
    
    # Create sample data
    data = {}
    
    # Identifiers
    data['encounter_id'] = range(1, n_samples + 1)
    data['patient_nbr'] = np.random.randint(100000, 999999, n_samples)
    
    # Demographics
    data['race'] = np.random.choice(['Caucasian', 'AfricanAmerican', 'Hispanic', 'Asian', 'Other', '?'], 
                                   n_samples, p=[0.5, 0.2, 0.15, 0.1, 0.03, 0.02])
    data['gender'] = np.random.choice(['Male', 'Female', 'Unknown/Invalid', '?'], 
                                     n_samples, p=[0.48, 0.48, 0.02, 0.02])
    data['age'] = np.random.choice(['[0-10)', '[10-20)', '[20-30)', '[30-40)', '[40-50)', 
                                   '[50-60)', '[60-70)', '[70-80)', '[80-90)', '[90-100)', '?'],
                                  n_samples, p=[0.01, 0.02, 0.05, 0.1, 0.15, 0.2, 0.2, 0.15, 0.1, 0.01, 0.01])
    
    # Weight (many missing values)
    data['weight'] = np.random.choice(['?'] * 800 + [f'[{i}-{i+10})' for i in range(0, 200, 10)], n_samples)
    
    # Admission details
    data['admission_type_id'] = np.random.choice([1, 2, 3, 4, 5, 6, 7, 8], n_samples, p=[0.4, 0.2, 0.15, 0.1, 0.05, 0.05, 0.03, 0.02])
    data['discharge_disposition_id'] = np.random.choice([1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29, 30], 
                                                       n_samples, p=[0.3, 0.1, 0.05, 0.05, 0.05, 0.05, 0.05, 0.05, 0.05, 0.05, 0.05, 0.05, 0.05, 0.05, 0.05, 0.05, 0.05, 0.05, 0.05, 0.05, 0.05, 0.05, 0.05, 0.05, 0.05, 0.05, 0.05, 0.05, 0.05, 0.05])
    data['admission_source_id'] = np.random.choice([1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25], 
                                                  n_samples, p=[0.2, 0.1, 0.1, 0.1, 0.1, 0.1, 0.1, 0.1, 0.1, 0.1, 0.1, 0.1, 0.1, 0.1, 0.1, 0.1, 0.1, 0.1, 0.1, 0.1, 0.1, 0.1, 0.1, 0.1, 0.1])
    
    # Time in hospital
    data['time_in_hospital'] = np.random.randint(1, 15, n_samples)
    
    # Medical procedures
    data['num_lab_procedures'] = np.random.randint(0, 100, n_samples)
    data['num_procedures'] = np.random.randint(0, 10, n_samples)
    data['num_medications'] = np.random.randint(0, 50, n_samples)
    data['number_outpatient'] = np.random.randint(0, 50, n_samples)
    data['number_emergency'] = np.random.randint(0, 20, n_samples)
    data['number_inpatient'] = np.random.randint(0, 20, n_samples)
    data['number_diagnoses'] = np.random.randint(1, 20, n_samples)
    
    # Diagnoses (ICD-9 codes)
    data['diag_1'] = np.random.choice(['250.01', '250.02', '250.03', '250.11', '250.12', '250.13', '250.21', '250.22', '250.23', '?'], 
                                     n_samples, p=[0.1, 0.1, 0.1, 0.1, 0.1, 0.1, 0.1, 0.1, 0.1, 0.1])
    data['diag_2'] = np.random.choice(['250.01', '250.02', '250.03', '250.11', '250.12', '250.13', '250.21', '250.22', '250.23', '?'], 
                                     n_samples, p=[0.1, 0.1, 0.1, 0.1, 0.1, 0.1, 0.1, 0.1, 0.1, 0.1])
    data['diag_3'] = np.random.choice(['250.01', '250.02', '250.03', '250.11', '250.12', '250.13', '250.21', '250.22', '250.23', '?'], 
                                     n_samples, p=[0.1, 0.1, 0.1, 0.1, 0.1, 0.1, 0.1, 0.1, 0.1, 0.1])
    
    # Medications
    medications = ['metformin', 'repaglinide', 'nateglinide', 'chlorpropamide', 'glimepiride', 
                   'acetohexamide', 'glipizide', 'glyburide', 'tolbutamide', 'pioglitazone', 
                   'rosiglitazone', 'acarbose', 'miglitol', 'troglitazone', 'tolazamide', 
                   'examide', 'citoglipton', 'insulin', 'glyburide-metformin', 'glipizide-metformin', 
                   'glimepiride-pioglitazone', 'metformin-rosiglitazone', 'metformin-pioglitazone']
    
    for med in medications:
        data[med] = np.random.choice(['No', 'Steady', 'Up', 'Down', '?'], n_samples, p=[0.4, 0.3, 0.1, 0.1, 0.1])
    
    # Other medication-related columns
    data['change'] = np.random.choice(['No', 'Ch', '?'], n_samples, p=[0.7, 0.25, 0.05])
    data['diabetesMed'] = np.random.choice(['No', 'Yes', '?'], n_samples, p=[0.3, 0.65, 0.05])
    
    # Readmission (target variable)
    # Create some correlation with other features
    readmission_proba = np.random.random(n_samples)
    
    # Increase probability for certain conditions
    readmission_proba += (data['time_in_hospital'] > 7) * 0.2
    readmission_proba += (data['num_medications'] > 20) * 0.15
    readmission_proba += (data['number_diagnoses'] > 10) * 0.1
    readmission_proba += (data['age'] == '[70-80)') * 0.1
    readmission_proba += (data['age'] == '[80-90)') * 0.15
    
    # Normalize probabilities
    readmission_proba = np.clip(readmission_proba, 0, 1)
    
    # Create readmission labels
    readmission_labels = []
    for prob in readmission_proba:
        if prob < 0.3:
            readmission_labels.append('NO')
        elif prob < 0.6:
            readmission_labels.append('>30')
        else:
            readmission_labels.append('<30')
    
    data['readmitted'] = readmission_labels
    
    # Create DataFrame
    df = pd.DataFrame(data)
    
    # Save to CSV
    output_path = Path("data/diabetic_data.csv")
    output_path.parent.mkdir(exist_ok=True)
    df.to_csv(output_path, index=False)
    
    print(f"✅ Sample data created with {n_samples} samples")
    print(f"✅ Data saved to {output_path}")
    print(f"✅ Readmission distribution: {df['readmitted'].value_counts().to_dict()}")
    
    return df

if __name__ == "__main__":
    create_sample_data()
