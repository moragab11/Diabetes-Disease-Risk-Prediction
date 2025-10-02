import tensorflow as tf
import numpy as np
import pandas as pd
import joblib

class DiabetesPredictor:
    def __init__(self, model_path='../models/diabetes_model_new.h5'):
        
        self.model = tf.keras.models.load_model(model_path)
        self.scaler = joblib.load('../models/scaler_new.pkl')
        self.features_info = joblib.load('../models/features_info_new.pkl')
        self.feature_order = self.features_info['feature_order']
        print("New model loaded successfully")
        
    
    def preprocess(self, features_dict):
        """Preprocessing Data with the scaler"""
        # ترتيب الـ features
        features_ordered = [features_dict[feature] for feature in self.feature_order]
        
        # تحويل لـ DataFrame علشان يتعامل مع الـ feature names
        features_df = pd.DataFrame([features_ordered], columns=self.feature_order)
        
        # تطبيق الـ scaling
        processed_features = self.scaler.transform(features_df)
        
        return processed_features
    
    def predict(self, features_dict):
        try:
            processed_features = self.preprocess(features_dict)
            prediction = self.model.predict(processed_features, verbose=0)
            probability = float(prediction[0][0])
            
            return {
                'probability': probability,
                'prediction': 'Diabetic' if probability > 0.5 else 'Non-Diabetic',
                'confidence': self._get_confidence(probability)
            }
            
        except Exception as e:
            return {'error': str(e)}
    
    def _get_confidence(self, prob):
        if prob > 0.7 or prob < 0.3:
            return 'High'
        elif prob > 0.6 or prob < 0.4:
            return 'Medium'
        else:
            return 'Low'

def main():
    predictor = DiabetesPredictor()
    
    test_cases = [
        {
            'Pregnancies': 1,
            'Glucose': 89,
            'BloodPressure': 66,
            'SkinThickness': 23,
            'Insulin': 94,
            'BMI': 28.1,
            'DiabetesPedigreeFunction': 0.167,
            'Age': 21
        },
        {
            'Pregnancies': 6,
            'Glucose': 148,
            'BloodPressure': 72,
            'SkinThickness': 35,
            'Insulin': 0,
            'BMI': 33.6,
            'DiabetesPedigreeFunction': 0.627,
            'Age': 50
        },
        {
            'Pregnancies': 2,
            'Glucose': 100,
            'BloodPressure': 70,
            'SkinThickness': 25,
            'Insulin': 80,
            'BMI': 25.0,
            'DiabetesPedigreeFunction': 0.4,
            'Age': 35
        }
    ]
    
    print("=== Diabetes Prediction Results ===")
    for i, patient in enumerate(test_cases):
        result = predictor.predict(patient)
        print(f"\nPatient {i+1}:")
        print(f"  Probability: {result['probability']:.4f}")
        print(f"  Prediction: {result['prediction']}")
        print(f"  Confidence: {result['confidence']}")

if __name__ == "__main__":
    main()