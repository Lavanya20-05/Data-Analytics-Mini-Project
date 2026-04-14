# ============================================================
#   Customer Churn Prediction System - CineMatch Team
#   Rajalakshmi Institute of Technology | AIML Department
#   Data Analytics Mini Project
# ============================================================

# STEP 1: Install required libraries (run once in terminal)
# pip install pandas numpy matplotlib seaborn scikit-learn

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.metrics import (accuracy_score, confusion_matrix,
                             classification_report, roc_auc_score,
                             roc_curve)
import warnings
warnings.filterwarnings('ignore')

# ============================================================
# STEP 2: Load Dataset
# Download from Kaggle: "Telco Customer Churn"
# https://www.kaggle.com/datasets/blastchar/telco-customer-churn
# Save as 'WA_Fn-UseC_-Telco-Customer-Churn.csv' in same folder
# ============================================================

print("=" * 60)
print("  CUSTOMER CHURN PREDICTION SYSTEM")
print("=" * 60)

df = pd.read_csv('WA_Fn-UseC_-Telco-Customer-Churn.csv')

# ============================================================
# STEP 3: Exploratory Data Analysis (EDA)
# ============================================================

print("\n[1] DATASET OVERVIEW")
print("-" * 40)
print(f"Shape       : {df.shape[0]} rows × {df.shape[1]} columns")
print(f"Columns     : {list(df.columns)}")
print("\nFirst 5 rows:")
print(df.head())

print("\n[2] MISSING VALUES & DATA TYPES")
print("-" * 40)
print(df.info())

# TotalCharges has hidden spaces - fix it
df['TotalCharges'] = pd.to_numeric(df['TotalCharges'], errors='coerce')
df.dropna(inplace=True)

print(f"\nMissing after fix: {df.isnull().sum().sum()}")

print("\n[3] CHURN DISTRIBUTION")
print("-" * 40)
churn_counts = df['Churn'].value_counts()
print(churn_counts)
print(f"\nChurn Rate: {round(churn_counts['Yes'] / len(df) * 100, 2)}%")

# ============================================================
# STEP 4: Visualization
# ============================================================

fig, axes = plt.subplots(2, 3, figsize=(16, 10))
fig.suptitle('Customer Churn - Exploratory Data Analysis', fontsize=16, fontweight='bold')

# Plot 1: Churn Distribution
churn_counts.plot(kind='bar', ax=axes[0, 0], color=['#2ecc71', '#e74c3c'], edgecolor='black')
axes[0, 0].set_title('Churn Distribution')
axes[0, 0].set_xlabel('Churn')
axes[0, 0].set_ylabel('Count')
axes[0, 0].tick_params(axis='x', rotation=0)

# Plot 2: Tenure vs Churn
df.groupby('Churn')['tenure'].plot(kind='hist', ax=axes[0, 1], alpha=0.7,
                                   bins=20, legend=True, color=['#3498db', '#e74c3c'])
axes[0, 1].set_title('Tenure Distribution by Churn')
axes[0, 1].set_xlabel('Tenure (months)')
axes[0, 1].legend(['No Churn', 'Churn'])

# Plot 3: Monthly Charges vs Churn
sns.boxplot(x='Churn', y='MonthlyCharges', data=df, ax=axes[0, 2],
            palette={'No': '#2ecc71', 'Yes': '#e74c3c'})
axes[0, 2].set_title('Monthly Charges vs Churn')

# Plot 4: Contract Type vs Churn
ct = df.groupby(['Contract', 'Churn']).size().unstack()
ct.plot(kind='bar', ax=axes[1, 0], color=['#2ecc71', '#e74c3c'], edgecolor='black')
axes[1, 0].set_title('Contract Type vs Churn')
axes[1, 0].tick_params(axis='x', rotation=15)
axes[1, 0].legend(['No Churn', 'Churn'])

# Plot 5: Internet Service vs Churn
isvc = df.groupby(['InternetService', 'Churn']).size().unstack()
isvc.plot(kind='bar', ax=axes[1, 1], color=['#2ecc71', '#e74c3c'], edgecolor='black')
axes[1, 1].set_title('Internet Service vs Churn')
axes[1, 1].tick_params(axis='x', rotation=15)
axes[1, 1].legend(['No Churn', 'Churn'])

# Plot 6: Payment Method vs Churn
pm = df.groupby(['PaymentMethod', 'Churn']).size().unstack()
pm.plot(kind='bar', ax=axes[1, 2], color=['#2ecc71', '#e74c3c'], edgecolor='black')
axes[1, 2].set_title('Payment Method vs Churn')
axes[1, 2].tick_params(axis='x', rotation=20)
axes[1, 2].legend(['No Churn', 'Churn'])

plt.tight_layout()
plt.savefig('eda_plots.png', dpi=150, bbox_inches='tight')
plt.show()
print("\n✔ EDA plots saved as 'eda_plots.png'")

# ============================================================
# STEP 5: Data Preprocessing
# ============================================================

print("\n[4] PREPROCESSING")
print("-" * 40)

# Drop irrelevant column
df.drop('customerID', axis=1, inplace=True)

# Encode binary Yes/No columns
binary_cols = ['Partner', 'Dependents', 'PhoneService', 'PaperlessBilling', 'Churn',
               'MultipleLines', 'OnlineSecurity', 'OnlineBackup', 'DeviceProtection',
               'TechSupport', 'StreamingTV', 'StreamingMovies']

le = LabelEncoder()
for col in binary_cols:
    if col in df.columns:
        df[col] = le.fit_transform(df[col].astype(str))

# One-hot encode multi-category columns
df = pd.get_dummies(df, columns=['InternetService', 'Contract', 'PaymentMethod'], drop_first=True)

# Encode gender
df['gender'] = le.fit_transform(df['gender'])

print(f"Final dataset shape: {df.shape}")
print("Features ready for modeling.")

# ============================================================
# STEP 6: Train-Test Split & Feature Scaling
# ============================================================

X = df.drop('Churn', axis=1)
y = df['Churn']

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y)

scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

print(f"\nTraining samples : {X_train.shape[0]}")
print(f"Testing samples  : {X_test.shape[0]}")

# ============================================================
# STEP 7: Logistic Regression Model
# ============================================================

print("\n[5] TRAINING LOGISTIC REGRESSION MODEL")
print("-" * 40)

model = LogisticRegression(max_iter=1000, random_state=42)
model.fit(X_train_scaled, y_train)

y_pred = model.predict(X_test_scaled)
y_prob = model.predict_proba(X_test_scaled)[:, 1]

# ============================================================
# STEP 8: Model Evaluation
# ============================================================

acc = accuracy_score(y_test, y_pred)
auc = roc_auc_score(y_test, y_prob)

print(f"\n✔ Accuracy  : {round(acc * 100, 2)}%")
print(f"✔ ROC-AUC   : {round(auc, 4)}")
print("\nClassification Report:")
print(classification_report(y_test, y_pred, target_names=['No Churn', 'Churn']))

# Confusion Matrix + ROC Curve
fig2, axes2 = plt.subplots(1, 2, figsize=(12, 5))
fig2.suptitle('Model Evaluation - Logistic Regression', fontsize=14, fontweight='bold')

# Confusion Matrix
cm = confusion_matrix(y_test, y_pred)
sns.heatmap(cm, annot=True, fmt='d', ax=axes2[0], cmap='Blues',
            xticklabels=['No Churn', 'Churn'],
            yticklabels=['No Churn', 'Churn'])
axes2[0].set_title(f'Confusion Matrix\nAccuracy: {round(acc*100,2)}%')
axes2[0].set_ylabel('Actual')
axes2[0].set_xlabel('Predicted')

# ROC Curve
fpr, tpr, _ = roc_curve(y_test, y_prob)
axes2[1].plot(fpr, tpr, color='#e74c3c', lw=2, label=f'ROC (AUC = {round(auc,3)})')
axes2[1].plot([0,1],[0,1], 'k--', lw=1)
axes2[1].set_xlim([0.0, 1.0])
axes2[1].set_ylim([0.0, 1.05])
axes2[1].set_xlabel('False Positive Rate')
axes2[1].set_ylabel('True Positive Rate')
axes2[1].set_title('ROC Curve')
axes2[1].legend(loc='lower right')

plt.tight_layout()
plt.savefig('model_evaluation.png', dpi=150, bbox_inches='tight')
plt.show()
print("✔ Model evaluation plots saved as 'model_evaluation.png'")

# ============================================================
# STEP 9: Feature Importance
# ============================================================

coef_df = pd.DataFrame({
    'Feature': X.columns,
    'Coefficient': model.coef_[0]
}).sort_values('Coefficient', key=abs, ascending=False).head(10)

plt.figure(figsize=(9, 5))
colors = ['#e74c3c' if c > 0 else '#2ecc71' for c in coef_df['Coefficient']]
plt.barh(coef_df['Feature'], coef_df['Coefficient'], color=colors, edgecolor='black')
plt.axvline(x=0, color='black', linewidth=0.8)
plt.title('Top 10 Feature Importances (Logistic Regression Coefficients)')
plt.xlabel('Coefficient Value')
plt.tight_layout()
plt.savefig('feature_importance.png', dpi=150, bbox_inches='tight')
plt.show()
print("✔ Feature importance plot saved as 'feature_importance.png'")

print("\n" + "=" * 60)
print("  PROJECT EXECUTION COMPLETE")
print(f"  Final Accuracy : {round(acc * 100, 2)}%")
print(f"  ROC-AUC Score  : {round(auc, 4)}")
print("=" * 60)