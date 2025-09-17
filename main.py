"""
Main script to run the complete Responsible AI pipeline for diabetic patient readmission prediction.
This script orchestrates the entire process from data preprocessing to dashboard deployment.
"""

import os
import sys
import subprocess
import time
from pathlib import Path

def print_header(title):
    """Print a formatted header."""
    print("\n" + "="*60)
    print(f"  {title}")
    print("="*60)

def print_step(step, description):
    """Print a formatted step."""
    print(f"\n🔄 Step {step}: {description}")
    print("-" * 40)

def run_script(script_path, description):
    """Run a Python script and handle errors."""
    print(f"Running {description}...")
    try:
        result = subprocess.run([sys.executable, script_path], 
                              capture_output=True, text=True, check=True)
        print(f"✅ {description} completed successfully!")
        return True
    except subprocess.CalledProcessError as e:
        print(f"❌ Error in {description}:")
        print(f"Error: {e.stderr}")
        return False
    except FileNotFoundError:
        print(f"❌ Script not found: {script_path}")
        return False

def check_requirements():
    """Check if required packages are installed."""
    print_header("Checking Requirements")
    
    required_packages = [
        'pandas', 'numpy', 'scikit-learn', 'xgboost', 
        'shap', 'fairlearn', 'streamlit', 'plotly', 
        'matplotlib', 'seaborn'
    ]
    
    missing_packages = []
    
    for package in required_packages:
        try:
            __import__(package)
            print(f"✅ {package}")
        except ImportError:
            print(f"❌ {package} - Missing")
            missing_packages.append(package)
    
    if missing_packages:
        print(f"\n⚠️  Missing packages: {', '.join(missing_packages)}")
        print("Please install them using: pip install -r requirements.txt")
        return False
    
    print("\n✅ All required packages are installed!")
    return True

def check_data_file():
    """Check if the diabetic_data.csv file exists."""
    print_header("Checking Data File")
    
    data_path = Path("data/diabetic_data.csv")
    
    if data_path.exists():
        print("✅ diabetic_data.csv found!")
        return True
    else:
        print("❌ diabetic_data.csv not found!")
        print("Please download the dataset and place it in the 'data/' directory.")
        print("Dataset: https://archive.ics.uci.edu/ml/datasets/diabetes+130-us+hospitals+for+years+1999-2008")
        return False

def create_directories():
    """Create necessary directories."""
    print_header("Creating Directories")
    
    directories = [
        "data", "models", "notebooks", "src", "results"
    ]
    
    for directory in directories:
        Path(directory).mkdir(exist_ok=True)
        print(f"✅ Created/verified directory: {directory}")

def run_data_preprocessing():
    """Run data preprocessing."""
    print_step(1, "Data Preprocessing")
    
    if not run_script("src/data_preprocessing.py", "Data preprocessing"):
        return False
    
    # Check if processed data files exist
    required_files = [
        "data/processed_features.csv",
        "data/processed_target.csv",
        "data/X_train.csv",
        "data/X_test.csv",
        "data/y_train.csv",
        "data/y_test.csv"
    ]
    
    for file in required_files:
        if not Path(file).exists():
            print(f"❌ Processed data file not found: {file}")
            return False
    
    print("✅ Data preprocessing completed successfully!")
    return True

def run_model_training():
    """Run model training."""
    print_step(2, "Model Training")
    
    if not run_script("src/model_training.py", "Model training"):
        return False
    
    # Check if model files exist
    required_files = [
        "models/baseline_model.pkl",
        "models/baseline_model_results.pkl"
    ]
    
    for file in required_files:
        if not Path(file).exists():
            print(f"❌ Model file not found: {file}")
            return False
    
    print("✅ Model training completed successfully!")
    return True

def run_explainability():
    """Run explainability analysis."""
    print_step(3, "Explainability Analysis")
    
    if not run_script("src/explainability.py", "Explainability analysis"):
        return False
    
    # Check if explainer files exist
    required_files = [
        "models/model_explainer.pkl",
        "models/dashboard_data.pkl"
    ]
    
    for file in required_files:
        if not Path(file).exists():
            print(f"❌ Explainer file not found: {file}")
            return False
    
    print("✅ Explainability analysis completed successfully!")
    return True

def run_fairness_analysis():
    """Run fairness analysis."""
    print_step(4, "Fairness Analysis")
    
    if not run_script("src/fairness_analysis.py", "Fairness analysis"):
        return False
    
    # Check if fairness files exist
    required_files = [
        "models/fairness_analysis.pkl",
        "models/mitigated_models.pkl",
        "models/mitigated_metrics.pkl"
    ]
    
    for file in required_files:
        if not Path(file).exists():
            print(f"❌ Fairness file not found: {file}")
            return False
    
    print("✅ Fairness analysis completed successfully!")
    return True

def launch_dashboard():
    """Launch the Streamlit dashboard."""
    print_step(5, "Launching Dashboard")
    
    print("🚀 Starting Streamlit dashboard...")
    print("The dashboard will open in your default web browser.")
    print("If it doesn't open automatically, go to: http://localhost:8501")
    print("\nTo stop the dashboard, press Ctrl+C in this terminal.")
    
    try:
        subprocess.run([sys.executable, "-m", "streamlit", "run", "src/dashboard.py"])
    except KeyboardInterrupt:
        print("\n✅ Dashboard stopped by user.")
    except Exception as e:
        print(f"❌ Error launching dashboard: {e}")

def main():
    """Main function to run the complete pipeline."""
    print_header("Responsible AI for Diabetic Patient Readmission Prediction")
    print("This script will run the complete pipeline from data preprocessing to dashboard deployment.")
    
    # Check requirements
    if not check_requirements():
        print("\n❌ Please install missing requirements and try again.")
        return
    
    # Check data file
    if not check_data_file():
        print("\n❌ Please provide the required data file and try again.")
        return
    
    # Create directories
    create_directories()
    
    # Run pipeline steps
    steps = [
        ("Data Preprocessing", run_data_preprocessing),
        ("Model Training", run_model_training),
        ("Explainability Analysis", run_explainability),
        ("Fairness Analysis", run_fairness_analysis)
    ]
    
    for step_name, step_function in steps:
        if not step_function():
            print(f"\n❌ Pipeline failed at {step_name}. Please check the errors above.")
            return
    
    print_header("Pipeline Completed Successfully!")
    print("All steps completed successfully. You can now:")
    print("1. Launch the dashboard using: python main.py --dashboard")
    print("2. Run individual components as needed")
    print("3. Explore the generated models and results")
    
    # Ask if user wants to launch dashboard
    if len(sys.argv) > 1 and sys.argv[1] == "--dashboard":
        launch_dashboard()
    else:
        print("\nTo launch the dashboard, run: python main.py --dashboard")

if __name__ == "__main__":
    main()
