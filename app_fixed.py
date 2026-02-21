from flask import Flask, render_template, request, jsonify, send_file
import pandas as pd
import numpy as np
from sklearn.preprocessing import LabelEncoder, OrdinalEncoder
from sklearn.impute import SimpleImputer
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns
import io
import base64
import warnings
warnings.filterwarnings("ignore")

app = Flask(__name__)

# Global variables
model_data = {}

def load_and_train_model():
    try:
        df = pd.read_csv("Diabetic_arts_pg.csv")
        allowed_classes = ["N", "P", "Y"]
        df = df[df["CLASS"].isin(allowed_classes)]

        X = df.drop("CLASS", axis=1)
        y = df["CLASS"]

        label_encoder = LabelEncoder()
        y_encoded = label_encoder.fit_transform(y)

        categorical_features = X.select_dtypes(include=["object"]).columns
        numeric_features = X.select_dtypes(exclude=["object"]).columns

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

        rf_model = Pipeline(steps=[
            ("preprocessor", preprocessor),
            ("classifier", RandomForestClassifier(
                n_estimators=500,
                class_weight="balanced",
                random_state=42,
                n_jobs=-1
            ))
        ])

        print("Training model...")
        rf_model.fit(X, y_encoded)
        y_pred = rf_model.predict(X)
        print("Model trained successfully!")

        return df, X, y_encoded, y_pred, rf_model, label_encoder
    except Exception as e:
        print(f"Error loading model: {str(e)}")
        raise e

def assign_cardiac_risk(row):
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
        return "Moderate"

# Initialize model on startup
print("Initializing model on startup...")
try:
    df, X, y, y_pred, rf_model, label_encoder = load_and_train_model()
    model_data = {
        'df': df,
        'X': X,
        'y': y,
        'y_pred': y_pred,
        'rf_model': rf_model,
        'label_encoder': label_encoder
    }
    print("Model initialized successfully!")
except Exception as e:
    print(f"Failed to initialize model: {str(e)}")
    model_data = {}

@app.route('/')
def home():
    return render_template('index.html')

@app.route('/load_model', methods=['GET'])
def load_model():
    try:
        if not model_data:
            # Try loading if not already loaded
            global df, X, y, y_pred, rf_model, label_encoder
            df, X, y, y_pred, rf_model, label_encoder = load_and_train_model()
            model_data['df'] = df
            model_data['X'] = X
            model_data['y'] = y
            model_data['y_pred'] = y_pred
            model_data['rf_model'] = rf_model
            model_data['label_encoder'] = label_encoder

        accuracy = accuracy_score(model_data['y'], model_data['y_pred'])
        class_counts = pd.Series(model_data['y']).value_counts().to_dict()

        return jsonify({
            'status': 'success',
            'total_patients': len(model_data['df']),
            'features': model_data['X'].shape[1],
            'accuracy': f"{accuracy:.4f}",
            'class_counts': class_counts
        })
    except Exception as e:
        return jsonify({'status': 'error', 'message': str(e)})

@app.route('/predict', methods=['POST'])
def predict():
    try:
        if not model_data:
            return jsonify({'status': 'error', 'message': 'Model not loaded. Please refresh the page.'})

        data = request.json

        new_patient = pd.DataFrame([{
            "ID": int(data['patient_id']),
            "No_Pation": int(data['no_pation']),
            "Gender": data['gender'],
            "AGE": int(data['age']),
            "Urea": float(data['urea']),
            "Cr": float(data['cr']),
            "HbA1c": float(data['hba1c']),
            "Chol": float(data['chol']),
            "TG": float(data['tg']),
            "HDL": float(data['hdl']),
            "LDL": float(data['ldl']),
            "VLDL": float(data['vldl']),
            "BMI": float(data['bmi'])
        }])

        X = model_data['X']
        rf_model = model_data['rf_model']
        label_encoder = model_data['label_encoder']

        new_patient = new_patient[X.columns]
        pred = rf_model.predict(new_patient)
        pred_class = label_encoder.inverse_transform(pred)[0]

        class_names = {'N': 'Normal (Non-Diabetic)', 'P': 'Pre-Diabetic', 'Y': 'Diabetic'}
        result = {
            'prediction': pred_class,
            'prediction_name': class_names[pred_class]
        }

        if pred_class == 'Y':
            risk = assign_cardiac_risk(new_patient.iloc[0])
            result['cardiac_risk'] = risk

        return jsonify({'status': 'success', 'result': result})
    except Exception as e:
        return jsonify({'status': 'error', 'message': str(e)})

@app.route('/confusion_matrix')
def confusion_matrix_plot():
    try:
        if not model_data:
            return "Model not loaded", 500

        y = model_data['y']
        y_pred = model_data['y_pred']

        cm = confusion_matrix(y, y_pred)

        fig, ax = plt.subplots(figsize=(8, 6))
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
                   xticklabels=['N', 'P', 'Y'], 
                   yticklabels=['N', 'P', 'Y'],
                   ax=ax, cbar_kws={'label': 'Count'})
        ax.set_xlabel('Predicted Class', fontsize=12)
        ax.set_ylabel('Actual Class', fontsize=12)
        ax.set_title('Confusion Matrix', fontsize=14, fontweight='bold')

        # Save to bytes
        img = io.BytesIO()
        plt.savefig(img, format='png', bbox_inches='tight', dpi=100)
        img.seek(0)
        plt.close(fig)

        return send_file(img, mimetype='image/png')
    except Exception as e:
        print(f"Error generating confusion matrix: {str(e)}")
        return str(e), 500

@app.route('/feature_importance')
def feature_importance_plot():
    try:
        if not model_data:
            return "Model not loaded", 500

        X = model_data['X']
        rf_model = model_data['rf_model']

        importances = rf_model.named_steps['classifier'].feature_importances_
        indices = np.argsort(importances)[::-1]

        fig, ax = plt.subplots(figsize=(10, 8))

        # Create horizontal bar chart
        y_pos = np.arange(len(importances))
        ax.barh(y_pos, importances[indices], color='mediumseagreen', edgecolor='darkgreen')
        ax.set_yticks(y_pos)
        ax.set_yticklabels(X.columns[indices])
        ax.invert_yaxis()  # Labels read top-to-bottom
        ax.set_xlabel('Importance Score', fontsize=12)
        ax.set_ylabel('Features', fontsize=12)
        ax.set_title('Feature Importance Analysis', fontsize=14, fontweight='bold')
        ax.grid(axis='x', alpha=0.3)

        # Add value labels on bars
        for i, v in enumerate(importances[indices]):
            ax.text(v + 0.001, i, f'{v:.4f}', va='center', fontsize=9)

        plt.tight_layout()

        # Save to bytes
        img = io.BytesIO()
        plt.savefig(img, format='png', bbox_inches='tight', dpi=100)
        img.seek(0)
        plt.close(fig)

        return send_file(img, mimetype='image/png')
    except Exception as e:
        print(f"Error generating feature importance: {str(e)}")
        return str(e), 500

@app.route('/test_chart')
def test_chart():
    '''Test endpoint to verify matplotlib is working'''
    try:
        fig, ax = plt.subplots(figsize=(6, 4))
        ax.plot([1, 2, 3, 4], [1, 4, 2, 3])
        ax.set_title('Test Chart')

        img = io.BytesIO()
        plt.savefig(img, format='png', bbox_inches='tight')
        img.seek(0)
        plt.close(fig)

        return send_file(img, mimetype='image/png')
    except Exception as e:
        return str(e), 500

if __name__ == '__main__':
    print("\n" + "="*60)
    print("🏥 Diabetic Classification System - Flask App")
    print("="*60)
    print("\nStarting Flask server...")
    print("Open your browser and go to: http://localhost:5000")
    print("\nPress CTRL+C to stop the server")
    print("="*60 + "\n")
    app.run(debug=True, port=5000, use_reloader=False)
