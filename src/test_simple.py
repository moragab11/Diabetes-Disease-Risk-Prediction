import tensorflow as tf
import numpy as np

def test_model_directly():
    try:
        model = tf.keras.models.load_model('../models/diabetes_model.h5')
        print("Model loadeddddddddd successfully")
        
        test_samples = [
            [1, 89, 66, 23, 94, 28.1, 0.167, 21],  # not sick
            [6, 148, 72, 35, 0, 33.6, 0.627, 50]   # sick
        ]
        
        for i, sample in enumerate(test_samples):
            sample_array = np.array([sample])
            prediction = model.predict(sample_array, verbose=0)
            probability = float(prediction[0][0])
            
            print(f"\nSample {i+1}:")
            print(f"Features: {sample}")
            print(f"Probability: {probability:.4f}")
            print(f"Prediction: {'Diabetic' if probability > 0.5 else 'Non-Diabetic'}")
            
    except Exception as e:
        print(f"Error: {e}")

if __name__ == "__main__":
    test_model_directly()