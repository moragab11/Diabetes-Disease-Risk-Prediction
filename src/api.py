from flask import Flask, request, jsonify
from predict import DiabetesPredictor

app = Flask(__name__)


try:
    predictor = DiabetesPredictor('../models/diabetes_model_new.h5')
    print("API started")
except Exception as e:
    print(f"Failed to start API: {e}")
    predictor = None

@app.route('/health', methods=['GET'])
def health_check():
    return jsonify({
        'status': 'healthy' if predictor else 'unhealthy',
        'model': 'diabetes_model_new',
        'message': 'Diabetes Prediction API with Retrained Model'
    })

@app.route('/predict', methods=['POST'])
def predict():
    if not predictor:
        return jsonify({'error': 'Predictor not initialized'}), 500
    
    try:
        data = request.get_json()
        
        if not data:
            return jsonify({'error': 'No JSON data provided'}), 400
        
        required_features = [
            'Pregnancies', 'Glucose', 'BloodPressure', 'SkinThickness',
            'Insulin', 'BMI', 'DiabetesPedigreeFunction', 'Age'
        ]
        
        # التحقق من وجود كل الـ features
        missing_features = [f for f in required_features if f not in data]
        if missing_features:
            return jsonify({'error': f'Missing features: {missing_features}'}), 400
        
        # التنبؤ
        result = predictor.predict(data)
        
        return jsonify(result)
        
    except Exception as e:
        return jsonify({'error': str(e)}), 500

if __name__ == '__main__':
    app.run(host='0.0.0.0', port=5000, debug=True)