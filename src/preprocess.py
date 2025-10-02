import joblib
import numpy as np
import pandas as pd
import os

class DiabetesPreprocessor:
    def __init__(self, models_dir='../models'):
        self.models_dir = models_dir
        self.scaler = joblib.load(os.path.join(models_dir, 'scaler_new.pkl'))
        self.features_info = joblib.load(os.path.join(models_dir, 'features_info_new.pkl'))
        self.feature_order = self.features_info['feature_order']
    
    def preprocess_single(self, features_dict):
        # ترتيب الـ features
        features_ordered = [features_dict[feature] for feature in self.feature_order]
        
        # تحويل لـ DataFrame
        features_df = pd.DataFrame([features_ordered], columns=self.feature_order)
        
        # تطبيق الـ scaling
        processed_features = self.scaler.transform(features_df)
        
        return processed_features[0]  # إرجاع array