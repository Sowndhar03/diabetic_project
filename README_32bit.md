# Diabetic Classification System - Flask Version (32-bit Compatible)

## 📋 Overview
Lightweight Flask-based web application for diabetic classification - **fully compatible with 32-bit Windows**.

## 🚀 Installation

1. Install dependencies:
```bash
pip install -r requirements.txt
```

2. Place your `Diabetic_arts_pg.csv` in the project folder

3. Run the application:
```bash
python app.py
```

4. Open browser and go to: http://localhost:5000

## 📁 Files
- `app.py` - Flask web application
- `templates/index.html` - Web interface
- `requirements.txt` - Dependencies (32-bit compatible)
- `randomforest_arts_pg.py` - Original console version

## ✨ Features
- Patient classification prediction
- Confusion matrix visualization
- Feature importance analysis
- Cardiac risk assessment
- Works on 32-bit Windows!

## 🛠️ Troubleshooting

If you get connection errors during installation:
```bash
pip install --no-cache-dir -r requirements.txt
```

Or install packages one by one:
```bash
pip install pandas==1.3.5
pip install numpy==1.21.6
pip install scikit-learn==1.0.2
pip install Flask==2.0.3
pip install matplotlib==3.5.3
pip install seaborn==0.12.2
```

## 💡 Note
This version uses Flask instead of Streamlit because Streamlit doesn't support 32-bit Windows.
