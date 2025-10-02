# Diabetes Prediction System

A comprehensive machine learning system for predicting diabetes risk with 76.6% accuracy. Built with neural networks and deployed as a REST API.

![Python](https://img.shields.io/badge/Python-3.9%2B-blue)
![TensorFlow](https://img.shields.io/badge/TensorFlow-2.13-orange)
![Scikit-learn](https://img.shields.io/badge/Scikit--learn-1.3-green)
![Flask](https://img.shields.io/badge/Flask-2.3-lightgrey)

## Features

- **Multiple ML Models**: Neural Network, Random Forest, Logistic Regression, XGBoost
- **High Accuracy**: 76.6% test accuracy with neural network
- **REST API**: Real-time predictions via Flask API
- **Comprehensive EDA**: Full exploratory data analysis
- **Model Retraining**: Scripts for continuous improvement
- **Production Ready**: Complete preprocessing and deployment pipeline

## Model Performance Comparison

| Model               | Accuracy | MSE   | Recall (Diabetic) | Best For           |
| ------------------- | -------- | ----- | ----------------- | ------------------ |
| Neural Network      | 76.6%    | 0.165 | 69%               | **Overall Best**   |
| Logistic Regression | 77.0%    | 0.23  | 56%               | Interpretability   |
| Random Forest       | 76.0%    | 0.24  | 60%               | Feature Importance |
| XGBoost             | 73.2%    | 0.268 | 55%               | Large Datasets     |

## Project Structure

Diabetes/
├── 📁 src/
│ ├── predict.py # Main prediction class
│ ├── api.py # Flask REST API
│ ├── preprocess.py # Data preprocessing
│ └── retrain_model.py # Model retraining script
├── 📁 models/
│ ├── diabetes_model_new.h5 # Trained neural network
│ ├── scaler_new.pkl # Feature scaler
│ └── features_info_new.pkl # Feature metadata
├── 📁 data/
│ └── diabetes.csv # Original dataset
├── 📄 requirements.txt # Dependencies
└── 📄 README.md # This file

## Quick Start

### 1. Installation

```bash
# Clone repository
git clone https://github.com/yourusername/chronic-disease-risk-prediction.git
cd chronic-disease-risk-prediction/Diabetes

# Install dependencies
pip install -r requirements.txt
```

### 2. Run Predictions

```python
from src.predict import DiabetesPredictor

# Initialize predictor
predictor = DiabetesPredictor()

# Make prediction
patient_data = {
    'Pregnancies': 2,
    'Glucose': 100,
    'BloodPressure': 70,
    'SkinThickness': 25,
    'Insulin': 80,
    'BMI': 25.0,
    'DiabetesPedigreeFunction': 0.4,
    'Age': 35
}

result = predictor.predict(patient_data)
print(result)
# Output: {'probability': 0.0705, 'prediction': 'Non-Diabetic', 'confidence': 'High'}
```

### 3. Start API Server

```bash
cd src
python api.py
```

### 4. Use API

```bash
curl -X POST http://localhost:5000/predict   -H "Content-Type: application/json"   -d '{
    "Pregnancies": 6,
    "Glucose": 148,
    "BloodPressure": 72,
    "SkinThickness": 35,
    "Insulin": 0,
    "BMI": 33.6,
    "DiabetesPedigreeFunction": 0.627,
    "Age": 50
  }'
```

Response:

```json
{
  "probability": 0.7281,
  "prediction": "Diabetic",
  "confidence": "High"
}
```

## Model Details

### Neural Network Architecture

```
Input (8 features)
├── Dense (64 units, ReLU) + Dropout (0.3)
├── Dense (32 units, ReLU) + Dropout (0.2)
├── Dense (16 units, ReLU) + Dropout (0.1)
└── Output (1 unit, Sigmoid)
```

### Feature Engineering

- **Log Transform**: Insulin, BMI, SkinThickness
- **Standard Scaling**: Glucose, BloodPressure
- **Power Transform**: DiabetesPedigreeFunction, Age, Pregnancies

## Dataset Information

The system uses the Pima Indians Diabetes Database with 768 samples and 8 features:

| Feature                  | Description                      | Range     |
| ------------------------ | -------------------------------- | --------- |
| Pregnancies              | Number of pregnancies            | 0-17      |
| Glucose                  | Plasma glucose concentration     | 0-199     |
| BloodPressure            | Diastolic blood pressure (mm Hg) | 0-122     |
| SkinThickness            | Triceps skin fold thickness (mm) | 0-99      |
| Insulin                  | 2-Hour serum insulin (mu U/ml)   | 0-846     |
| BMI                      | Body mass index (kg/m²)          | 0-67.1    |
| DiabetesPedigreeFunction | Diabetes pedigree function       | 0.08-2.42 |
| Age                      | Age in years                     | 21-81     |

## Development

### Retrain Model

```bash
python src/retrain_model.py
```

### Run Tests

```bash
python src/predict.py  # Test predictions
python src/test_simple.py  # Basic model test
```

## API Endpoints

| Method | Endpoint | Description              |
| ------ | -------- | ------------------------ |
| GET    | /health  | API health check         |
| POST   | /predict | Make diabetes prediction |

### Prediction Request Format

```json
{
  "Pregnancies": 2,
  "Glucose": 100,
  "BloodPressure": 70,
  "SkinThickness": 25,
  "Insulin": 80,
  "BMI": 25.0,
  "DiabetesPedigreeFunction": 0.4,
  "Age": 35
}
```

## Model Interpretation

The neural network achieved the best balance between accuracy and recall for diabetic patients. Key findings:

- Glucose levels are the strongest predictor
- BMI and Age show significant correlation with diabetes risk
- Insulin levels require log transformation due to high skewness
- The model maintains high confidence (Low False Positive rate)

## License

The dataset used in this project is the **Pima Indians Diabetes Database**, originally provided by the National Institute of Diabetes and Digestive and Kidney Diseases (NIDDK), and made publicly available on [Kaggle](https://www.kaggle.com/datasets/uciml/pima-indians-diabetes-database).

## Author

Mohamed Ragab - [GitHub Profile](https://github.com/moragab11)
