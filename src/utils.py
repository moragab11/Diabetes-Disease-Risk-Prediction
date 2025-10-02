import json
import joblib
import tensorflow as tf

def load_model_artifacts():
    model = tf.keras.models.load_model('../models/diabetes_model.h5')
    scalers_dict = joblib.load('../models/scalers_dict.pkl')
    features_info = joblib.load('../models/features_info.pkl')
    
    return model, scalers_dict, features_info

def validate_input_features(features_dict, expected_features):
    missing_features = set(expected_features) - set(features_dict.keys())
    if missing_features:
        raise ValueError(f"Missing features: {missing_features}")
    
    return True

def save_prediction_log(prediction_data, log_file='prediction_log.json'):
    try:
        with open(log_file, 'a') as f:
            json.dump(prediction_data, f)
            f.write('\n')
    except Exception as e:
        print(f"Logging failed: {e}")