# ===========================================================================
# Random Forest – 3-Class Classification
# Diabetic classification and Cardiac Risk Factor Prediction
# ===========================================================================

import pandas as pd

from sklearn.preprocessing import LabelEncoder, OrdinalEncoder
from sklearn.impute import SimpleImputer
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report
import warnings
warnings.filterwarnings("ignore")
# -----------------------------
# 1. Load data
# -----------------------------
df = pd.read_csv("Diabetic_arts_pg.csv")
print(df)
# -----------------------------
# 2. Features and target
# -----------------------------
X = df.drop("CLASS", axis=1)
y = df["CLASS"]

# Force only three class labels (N, P, Y)
allowed_classes = ["N", "P", "Y"]
df = df[df["CLASS"].isin(allowed_classes)]

X = df.drop("CLASS", axis=1)
y = df["CLASS"]

# Encode target
label_encoder = LabelEncoder()
y = label_encoder.fit_transform(y)  # N=0, P=1, Y=2

print("Class mapping:", dict(zip(label_encoder.classes_, range(3))))
print("Class counts:\n", pd.Series(y).value_counts(), "\n")

# -----------------------------
# 3. Feature types
# -----------------------------
categorical_features = X.select_dtypes(include=["object"]).columns
numeric_features = X.select_dtypes(exclude=["object"]).columns

# -----------------------------
# 4. Preprocessing
# -----------------------------
numeric_transformer = SimpleImputer(strategy="median")

categorical_transformer = Pipeline(steps=[
    ("imputer", SimpleImputer(strategy="most_frequent")),
    ("encoder", OrdinalEncoder())
])

preprocessor = ColumnTransformer(
    transformers=[
        ("num", numeric_transformer, numeric_features),
        ("cat", categorical_transformer, categorical_features)
    ]
)

# -----------------------------
# 5. Random Forest model
# -----------------------------
rf_model = Pipeline(steps=[
    ("preprocessor", preprocessor),
    ("classifier", RandomForestClassifier(
        n_estimators=500,
        class_weight="balanced",
        random_state=42,
        n_jobs=-1
    ))
])

# -----------------------------
# 6. Train on FULL dataset
# -----------------------------
rf_model.fit(X, y)

# -----------------------------
# 7. Training predictions
# -----------------------------
y_pred = rf_model.predict(X)

# -----------------------------
# 8. Classification results
# -----------------------------
print("=== Random Forest Training Results (3 Classes) ===\n")

print(f"Training Accuracy: {accuracy_score(y, y_pred):.4f}\n")

print("Confusion Matrix:")
print(confusion_matrix(y, y_pred))
print()

print("Classification Report:")
print(
    classification_report(
        y,
        y_pred,
        target_names=label_encoder.classes_,
        zero_division=0
    )
)

# -----------------------------
# 9. Example prediction
# -----------------------------
new_patient = pd.DataFrame([{
    "ID":3320,
    "No_Pation":5959,
    "Gender": "F",
    "AGE": 52,
    "Urea": 38,
    "Cr": 1.1,
    "HbA1c": 7.2,
    "Chol": 210,
    "TG": 180,
    "HDL": 38,
    "LDL": 130,
    "VLDL": 36,
    "BMI": 31
}])

# Ensure column order matches training data
new_patient = new_patient[X.columns]

pred = rf_model.predict(new_patient)
print("Predicted class:", label_encoder.inverse_transform(pred)[0])

# =========================================
# Random Forest – Training Graphs
# =========================================

import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np

# -----------------------------
# 1. Confusion Matrix Heatmap
# -----------------------------
cm = confusion_matrix(y, y_pred)
classes = label_encoder.classes_

plt.figure(figsize=(6,5))
sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
            xticklabels=classes, yticklabels=classes)
plt.xlabel("Predicted Class")
plt.ylabel("True Class")
plt.title("Training Confusion Matrix")
plt.show()

# -----------------------------
# 2. Feature Importances
# -----------------------------
# Get feature importances from RandomForest
importances = rf_model.named_steps['classifier'].feature_importances_
feature_names = X.columns

# Sort descending
indices = np.argsort(importances)[::-1]

plt.figure(figsize=(10,6))
sns.barplot(
    x=importances[indices],
    y=feature_names[indices],
    color="mediumseagreen"  # simpler than palette
)
plt.xlabel("Importance")
plt.ylabel("Feature")
plt.title("Random Forest Feature Importances")
plt.show()




# Assuming df is your DataFrame loaded with all patients, including 'Y' column

# Filter only diabetic patients (assuming Y column holds 'Diabeitc', 'N', 'P')
df_diabetic = df[df['CLASS'] == 'Y'].copy()

# Define the cardiac risk assignment function
def assign_risk(row):
    if (row['HbA1c'] >= 8 and row['BMI'] >= 35 and row['HDL'] < 35 and 
        row['LDL'] < 55 and row['VLDL'] < 20):
        return "Very High"
    elif (7 <= row['HbA1c'] < 8 and 30 <= row['BMI'] < 35 and 35 <= row['HDL'] <= 40 and
          row['LDL'] < 70 and row['VLDL'] < 25):
        return "High"
    elif (row['HbA1c'] < 7 and row['BMI'] < 30 and row['HDL'] > 40 and
          row['LDL'] < 100 and row['VLDL'] < 30):
        return "Moderate"
    else:
        return "Moderate"  # You can change this fallback if needed

# Apply the risk assignment only on diabetic patients
df_diabetic['Cardiac_Risk'] = df_diabetic.apply(assign_risk, axis=1)

print(df_diabetic[['ID', 'No_Pation', 'HbA1c', 'BMI', 'HDL', 'LDL', 'VLDL', 'Cardiac_Risk']])


print("--------------------Predicted Results -----------------------")
print(df_diabetic[['ID', 'No_Pation', 'HbA1c', 'BMI', 'HDL', 'LDL', 'VLDL', 'Cardiac_Risk']].head(50))

# Now df_diabetic contains only diabetic patients with their cardiac risk category
pd.set_option('display.max_rows', None)
pd.set_option('display.max_columns', None)
pd.set_option('display.width', 1000)
pd.set_option('display.max_colwidth', None)
print(df_diabetic[['ID', 'No_Pation', 'HbA1c', 'BMI', 'HDL', 'LDL', 'VLDL', 'Cardiac_Risk']])

def print_in_batches(df, batch_size=50):
    total_records = len(df)
    for start in range(0, total_records, batch_size):
        end = min(start + batch_size, total_records)
        print(f"\nRecords {start + 1} to {end}:\n")
        print(df.iloc[start:end][['ID', 'No_Pation', 'HbA1c', 'BMI', 'HDL', 'LDL', 'VLDL', 'Cardiac_Risk']].to_string(index=False))
        if end < total_records:
            input("\nPress Enter to continue...")
        else:
            print("\nDisplayed all records.")

#print_in_batches(df_diabetic)
