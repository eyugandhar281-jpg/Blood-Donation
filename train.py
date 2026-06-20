import os
import urllib.request
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import joblib

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix, classification_report

def download_dataset(data_path):
    """
    Downloads the Blood Transfusion Service Center dataset from UCI repository
    and saves it to the local data path.
    """
    os.makedirs(os.path.dirname(data_path), exist_ok=True)
    url = "https://archive.ics.uci.edu/ml/machine-learning-databases/blood-transfusion/transfusion.data"
    print(f"Downloading dataset from: {url}")
    try:
        urllib.request.urlretrieve(url, data_path)
        print(f"Dataset successfully downloaded and saved to: {data_path}")
    except Exception as e:
        print(f"Error downloading dataset: {e}")
        raise e

def load_and_preprocess_data(data_path):
    """
    Loads dataset, cleans column names, checks for missing values,
    and returns features (X) and target (y).
    """
    if not os.path.exists(data_path):
        download_dataset(data_path)
        
    df = pd.read_csv(data_path)
    
    # Display dataset info
    print("\n" + "="*50)
    print("EXPLORATORY DATA ANALYSIS (EDA)")
    print("="*50)
    print("\n--- Dataset Shape ---")
    print(df.shape)
    
    print("\n--- First 5 Rows of Raw Data ---")
    print(df.head())
    
    # Rename columns to standard features
    column_mapping = {
        'Recency (months)': 'Recency',
        'Frequency (times)': 'Frequency',
        'Monetary (c.c. blood)': 'Monetary',
        'Time (months)': 'Time',
        'whether he/she donated blood in March 2007': 'Target'
    }
    df = df.rename(columns=column_mapping)
    
    print("\n--- Renamed Columns ---")
    print(df.columns.tolist())
    
    print("\n--- Dataset Summary Information ---")
    df.info()
    
    print("\n--- Missing Values ---")
    missing_vals = df.isnull().sum()
    print(missing_vals)
    # Handle missing values if any (though there shouldn't be any in this UCI dataset)
    if missing_vals.sum() > 0:
        print("Handling missing values (dropping rows with NaNs)...")
        df = df.dropna()
        
    print("\n--- Summary Statistics ---")
    print(df.describe())
    
    print("\n--- Target Class Distribution ---")
    class_dist = df['Target'].value_counts()
    class_dist_pct = df['Target'].value_counts(normalize=True) * 100
    for val, count in class_dist.items():
        print(f"Class {val}: {count} ({class_dist_pct[val]:.2f}%)")
        
    X = df[['Recency', 'Frequency', 'Monetary', 'Time']]
    y = df['Target']
    
    return X, y, df

def create_visualizations(df, best_model_name, best_confusion_matrix, best_model_pipeline, plots_dir="plots"):
    """
    Generates and saves visual plots for dataset features, correlations, class distribution,
    confusion matrix, and feature importances.
    """
    os.makedirs(plots_dir, exist_ok=True)
    sns.set_theme(style="whitegrid")
    
    # 1. Class Distribution Plot
    plt.figure(figsize=(6, 5))
    ax = sns.countplot(x='Target', data=df, palette='Set2')
    plt.title('Target Class Distribution (0 = No, 1 = Yes)', fontsize=14, fontweight='bold', pad=15)
    plt.xlabel('Donated Blood in Given Period', fontsize=12)
    plt.ylabel('Count of Donors', fontsize=12)
    # Add counts on top of bars
    for p in ax.patches:
        ax.annotate(f'{int(p.get_height())}', (p.get_x() + p.get_width() / 2., p.get_height()),
                    ha='center', va='center', xytext=(0, 5), textcoords='offset points', fontsize=10, fontweight='bold')
    plt.tight_layout()
    plt.savefig(os.path.join(plots_dir, 'class_distribution.png'), dpi=150)
    plt.close()
    
    # 2. Correlation Heatmap
    plt.figure(figsize=(8, 6))
    corr_matrix = df.corr()
    sns.heatmap(corr_matrix, annot=True, cmap='coolwarm', fmt=".2f", linewidths=0.5, cbar=True, square=True)
    plt.title('Feature Correlation Matrix', fontsize=14, fontweight='bold', pad=15)
    plt.tight_layout()
    plt.savefig(os.path.join(plots_dir, 'correlation_heatmap.png'), dpi=150)
    plt.close()
    
    # 3. Feature Distributions (Pairplot & Histograms)
    features = ['Recency', 'Frequency', 'Monetary', 'Time']
    fig, axes = plt.subplots(2, 2, figsize=(12, 10))
    axes = axes.ravel()
    
    colors = ['#1f77b4', '#ff7f0e', '#2ca02c', '#d62728']
    for i, feature in enumerate(features):
        sns.histplot(data=df, x=feature, hue='Target', kde=True, ax=axes[i], palette='Set1', multiple='stack')
        axes[i].set_title(f'Distribution of {feature}', fontsize=12, fontweight='bold')
        axes[i].set_xlabel(feature, fontsize=10)
        axes[i].set_ylabel('Count', fontsize=10)
    plt.suptitle('Features Distributions colored by Target', fontsize=16, fontweight='bold', y=0.98)
    plt.tight_layout()
    plt.savefig(os.path.join(plots_dir, 'feature_distributions.png'), dpi=150)
    plt.close()
    
    # 4. Best Model Confusion Matrix
    plt.figure(figsize=(6, 5))
    sns.heatmap(best_confusion_matrix, annot=True, fmt='d', cmap='Blues', cbar=False,
                xticklabels=['Not Donated (0)', 'Donated (1)'],
                yticklabels=['Not Donated (0)', 'Donated (1)'])
    plt.title(f'Confusion Matrix - {best_model_name} (Best Model)', fontsize=13, fontweight='bold', pad=15)
    plt.xlabel('Predicted Label', fontsize=11)
    plt.ylabel('True Label', fontsize=11)
    plt.tight_layout()
    plt.savefig(os.path.join(plots_dir, 'best_model_confusion_matrix.png'), dpi=150)
    plt.close()
    
    # 5. Feature Importance (If applicable)
    # Check if the best classifier is Random Forest or Decision Tree
    clf = best_model_pipeline.named_steps['classifier']
    importances = None
    if hasattr(clf, 'feature_importances_'):
        importances = clf.feature_importances_
    elif hasattr(clf, 'coef_'):
        # For Logistic Regression, we can use absolute values of coefficients as importance
        importances = np.abs(clf.coef_[0])
        
    if importances is not None:
        plt.figure(figsize=(8, 5))
        feat_importances = pd.Series(importances, index=features)
        feat_importances = feat_importances.sort_values(ascending=True)
        feat_importances.plot(kind='barh', color='#4c72b0')
        plt.title(f'Feature Importance ({best_model_name})', fontsize=14, fontweight='bold', pad=15)
        plt.xlabel('Importance Score', fontsize=12)
        plt.ylabel('Features', fontsize=12)
        plt.tight_layout()
        plt.savefig(os.path.join(plots_dir, 'feature_importance.png'), dpi=150)
        plt.close()
        print(f"Feature importance plot saved for {best_model_name}.")
    else:
        # If best model doesn't support easy importances (e.g. KNN, SVM with non-linear kernel),
        # generate feature importance using a Random Forest model as a baseline.
        print(f"{best_model_name} does not directly support feature importances. Generating feature importance baseline using Random Forest...")
        rf = RandomForestClassifier(random_state=42)
        rf.fit(best_model_pipeline.named_steps['scaler'].transform(df[features]), df['Target'])
        plt.figure(figsize=(8, 5))
        feat_importances = pd.Series(rf.feature_importances_, index=features)
        feat_importances = feat_importances.sort_values(ascending=True)
        feat_importances.plot(kind='barh', color='#e056fd')
        plt.title('Baseline Feature Importance (Random Forest)', fontsize=14, fontweight='bold', pad=15)
        plt.xlabel('Importance Score', fontsize=12)
        plt.ylabel('Features', fontsize=12)
        plt.tight_layout()
        plt.savefig(os.path.join(plots_dir, 'feature_importance.png'), dpi=150)
        plt.close()
        print("Feature importance baseline plot saved using Random Forest.")

def train_and_evaluate(X, y, df, base_dir=None):
    """
    Splits data, trains Logistic Regression, Random Forest, Decision Tree, KNN, and SVM,
    compares performance, plots visualizations and saves the best model.
    """
    if base_dir is None:
        base_dir = os.path.dirname(os.path.abspath(__file__)) if '__file__' in locals() else '.'
        
    # Train-test split (80-20)
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
    
    # Initialize classifiers
    models = {
        'Logistic Regression': LogisticRegression(random_state=42, max_iter=1000),
        'Random Forest': RandomForestClassifier(random_state=42),
        'Decision Tree': DecisionTreeClassifier(random_state=42),
        'K-Nearest Neighbors': KNeighborsClassifier(),
        'Support Vector Machine': SVC(random_state=42, probability=True)
    }
    
    performance_metrics = {}
    trained_pipelines = {}
    confusion_matrices = {}
    
    print("\n" + "="*50)
    print("MODEL TRAINING & EVALUATION")
    print("="*50)
    
    for name, model in models.items():
        print(f"\n--- Training {name} ---")
        # Define the pipeline with standard scaling and classifier
        pipeline = Pipeline([
            ('scaler', StandardScaler()),
            ('classifier', model)
        ])
        
        # Fit model pipeline
        pipeline.fit(X_train, y_train)
        trained_pipelines[name] = pipeline
        
        # Predict
        y_pred = pipeline.predict(X_test)
        
        # Calculate metrics
        acc = accuracy_score(y_test, y_pred)
        prec = precision_score(y_test, y_pred, zero_division=0)
        rec = recall_score(y_test, y_pred, zero_division=0)
        f1 = f1_score(y_test, y_pred, zero_division=0)
        cm = confusion_matrix(y_test, y_pred)
        report = classification_report(y_test, y_pred, zero_division=0)
        
        performance_metrics[name] = {
            'Accuracy': acc,
            'Precision': prec,
            'Recall': rec,
            'F1 Score': f1
        }
        confusion_matrices[name] = cm
        
        print(f"Accuracy:  {acc:.4f}")
        print(f"Precision: {prec:.4f}")
        print(f"Recall:    {rec:.4f}")
        print(f"F1 Score:  {f1:.4f}")
        print("\nConfusion Matrix:")
        print(cm)
        print("\nClassification Report:")
        print(report)
        
    # Model comparison table
    df_metrics = pd.DataFrame(performance_metrics).T
    print("\n" + "="*50)
    print("MODEL PERFORMANCE COMPARISON")
    print("="*50)
    print(df_metrics.to_string())
    
    # Model selection based on Accuracy and F1 Score
    # We rank by a combined score: (Accuracy + F1 Score) / 2
    best_model_name = None
    best_combined_score = -1
    best_accuracy = -1
    best_f1 = -1
    
    for name, metrics in performance_metrics.items():
        acc = metrics['Accuracy']
        f1 = metrics['F1 Score']
        combined = (acc + f1) / 2.0
        
        # Select best model based on accuracy and F1 score
        # Tie break on F1 score, then Accuracy
        if combined > best_combined_score:
            best_combined_score = combined
            best_model_name = name
            best_accuracy = acc
            best_f1 = f1
        elif combined == best_combined_score:
            if f1 > best_f1:
                best_model_name = name
                best_accuracy = acc
                best_f1 = f1
                
    print("\n" + "="*50)
    print(f"BEST MODEL SELECTED: {best_model_name}")
    print(f"Accuracy: {best_accuracy:.4f} | F1 Score: {best_f1:.4f}")
    print("="*50)
    
    # Save visualizations
    print("\nGenerating visual plots...")
    plots_dir = os.path.join(base_dir, "plots")
    create_visualizations(
        df=df,
        best_model_name=best_model_name,
        best_confusion_matrix=confusion_matrices[best_model_name],
        best_model_pipeline=trained_pipelines[best_model_name],
        plots_dir=plots_dir
    )
    print(f"All visualizations saved successfully in the '{plots_dir}' directory.")
    
    # Save model pipeline
    model_output_path = os.path.join(base_dir, "blood_donation_model.pkl")
    print(f"\nSaving the best model ({best_model_name}) pipeline to {model_output_path}...")
    joblib.dump(trained_pipelines[best_model_name], model_output_path)
    print("Model saved successfully.")
    
    # Save a text file with comparison metrics for verification
    metrics_summary_path = os.path.join(base_dir, "model_comparison.txt")
    with open(metrics_summary_path, 'w') as f:
        f.write("=== Model Performance Comparison ===\n\n")
        f.write(df_metrics.to_string())
        f.write(f"\n\nBest Model Selected: {best_model_name}\n")
        f.write(f"Accuracy: {best_accuracy:.4f}\n")
        f.write(f"F1 Score: {best_f1:.4f}\n")
    print(f"Metrics summary saved to {metrics_summary_path}.")

if __name__ == "__main__":
    # Define directories relative to script location
    script_dir = os.path.dirname(os.path.abspath(__file__)) if '__file__' in locals() else '.'
    data_file_path = os.path.join(script_dir, "data", "blood_donation.csv")
    
    # Load and clean dataset
    X, y, df = load_and_preprocess_data(data_file_path)
    
    # Train, evaluate, visualize, and save model
    train_and_evaluate(X, y, df, base_dir=script_dir)
