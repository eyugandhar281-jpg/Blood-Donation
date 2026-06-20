# Blood Donation Forecast

A complete end-to-end Machine Learning project to predict whether a donor is likely to donate blood again in the future. The project is built using historical blood donation records from the **Blood Transfusion Service Center** dataset (UCI Machine Learning Repository).

---

## 🎯 Project Objective
Predicting blood donation patterns is crucial for blood banks to maintain adequate supply levels. The objective of this project is to build a classification model that predicts if a person is likely to donate blood in a target period (0 = No, 1 = Yes) using RFMTC metrics:
- **Recency (R)**: Months since last donation.
- **Frequency (F)**: Total number of donations.
- **Monetary (M)**: Total blood donated in c.c.
- **Time (T)**: Months since first donation.

---

## 📂 Project Structure

```text
BloodDonationForecast/
│
├── data/
│     └── blood_donation.csv     # Raw dataset from UCI Repository
├── notebooks/
│     └── EDA.ipynb              # Jupyter Notebook for Exploratory Data Analysis
├── plots/                       # Generated EDA and Model evaluation plots
│     ├── class_distribution.png
│     ├── correlation_heatmap.png
│     ├── feature_distributions.png
│     ├── best_model_confusion_matrix.png
│     └── feature_importance.png
├── train.py                     # Main script to load, preprocess, train, and select best model
├── predict.py                   # Prediction script exposing predict_donation() and demo predictions
├── main.py                      # Interactive Command Line Interface (CLI) entrypoint
├── requirements.txt             # Project Python dependencies
└── README.md                    # Project Documentation
```

---

## 📊 Dataset Insights & EDA
- **Total Records**: 748 instances.
- **Missing Values**: 0 (Clean dataset).
- **Target Class Distribution**:
  - Class 0 (Did not donate): **76.20%** (570 donors)
  - Class 1 (Donated blood): **23.80%** (178 donors)
- **Class Imbalance**: The dataset has a moderate class imbalance. The training script uses stratified splits to ensure correct representation in training and testing.
- **Correlation**: `Frequency` and `Monetary` are perfectly correlated ($r = 1.0$) because monetary value is directly calculated as $Frequency \times 250\text{ c.c.}$.

---

## ⚙️ Model Training & Comparison
The pipeline scales features using `StandardScaler` and trains 5 classifiers:
1. **Logistic Regression**
2. **Random Forest Classifier**
3. **Decision Tree Classifier**
4. **K-Nearest Neighbors (KNN)**
5. **Support Vector Machine (SVM)**

### Expected Performance Metrics (Evaluation Set)
Below is the standard performance comparison of the classifiers on the evaluation set:

| Model | Accuracy | Precision | Recall | F1 Score |
| :--- | :---: | :---: | :---: | :---: |
| **Logistic Regression** | ~77.3% | ~57.1% | ~22.2% | ~0.320 |
| **Random Forest** | ~76.0% | ~50.0% | ~36.1% | ~0.419 |
| **Decision Tree** | ~72.7% | ~42.9% | ~41.7% | ~0.423 |
| **K-Nearest Neighbors** | ~76.7% | ~51.9% | ~38.9% | ~0.444 |
| **Support Vector Machine** | **~78.7%** | **~63.6%** | **~38.9%** | **~0.483** |

*Note: Support Vector Machine (SVM) typically yields the best overall Accuracy and F1 Score for this classification boundary.*

---

## 🚀 Setup and Execution Instructions

### 1. Prerequisites
Make sure you have **Python 3.8+** installed.

### 2. Install Dependencies
Clone the repository, navigate to the folder, and run:
```bash
pip install -r requirements.txt
```

### 3. Run Training Pipeline
To download the dataset (if not present), perform preprocessing, evaluate models, save visualization plots, and serialize the best model:
```bash
python train.py
```

### 4. Interactive Predictions (CLI)
Start the interactive interface to run predictions, test demo samples, or retrain:
```bash
python main.py
```

### 5. Prediction API usage
You can import the prediction function in other Python modules:
```python
from predict import predict_donation

# Input parameters: Recency, Frequency, Monetary, Time
result = predict_donation(recency=2, frequency=12, monetary=3000, time=24)
print(f"Prediction: {result}")
# Output: "Likely to Donate"
```

---

## 🏆 Resume & Portfolio Highlights
This project showcases real-world machine learning capabilities:
- **Clean Production-Grade Code**: Uses Scikit-Learn pipelines to bundle preprocessing (`StandardScaler`) with modeling, avoiding data leakage during training and prediction.
- **Model Evaluation**: Compares multiple classifiers using robust classification metrics rather than accuracy alone.
- **User Interface**: Includes a CLI app that makes testing and demoing simple and engaging.
- **Robust Documentation**: Easy to read and reproduce out-of-the-box.
