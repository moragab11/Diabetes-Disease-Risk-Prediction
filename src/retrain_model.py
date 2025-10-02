import joblib
import pandas as pd
import tensorflow as tf
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, confusion_matrix

def load_and_prepare_data():
    """تحميل وتحضير البيانات"""
    try:
        # استخدام البيانات الأصلية من notebook
        # أو تحميل من ملف إذا موجود
        df = pd.read_csv('../data/diabetes.csv')  # غير المسار حسب مكان ملفك
        print(f"Data loaded: {df.shape}")
        return df
    except:
        # إذا مش موجود، نستخدم البيانات المحفوظة
        X_train = pd.read_csv('../models/X_train.csv')
        y_train = pd.read_csv('../models/y_train.csv')
        X_test = pd.read_csv('../models/X_test.csv') 
        y_test = pd.read_csv('../models/y_test.csv')
        return X_train, y_train, X_test, y_test

def create_simple_model(input_dim):
    """إنشاء نموذج أبسط"""
    model = tf.keras.Sequential([
        tf.keras.layers.Dense(64, activation='relu', input_shape=(input_dim,)),
        tf.keras.layers.Dropout(0.3),
        tf.keras.layers.Dense(32, activation='relu'),
        tf.keras.layers.Dropout(0.2),
        tf.keras.layers.Dense(16, activation='relu'),
        tf.keras.layers.Dropout(0.1),
        tf.keras.layers.Dense(1, activation='sigmoid')
    ])
    
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=0.001),
        loss='binary_crossentropy',
        metrics=['accuracy', 'mse']
    )
    
    return model

def retrain_model():
    """إعادة تدريب النموذج"""
    print("=== Retraining Model ===")
    
    try:
        # تحميل البيانات
        data = load_and_prepare_data()
        
        if isinstance(data, pd.DataFrame):
            # إذا جينا من ملف CSV
            X = data.drop('Outcome', axis=1)
            y = data['Outcome']
            X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
        else:
            # إذا جينا من ملفات منفصلة
            X_train, y_train, X_test, y_test = data
        
        print(f"Training data: {X_train.shape}")
        print(f"Test data: {X_test.shape}")
        print(f"Class distribution - Train: {y_train.value_counts().to_dict()}")
        print(f"Class distribution - Test: {y_test.value_counts().to_dict()}")
        
        # preprocessing بسيط
        scaler = StandardScaler()
        X_train_scaled = scaler.fit_transform(X_train)
        X_test_scaled = scaler.transform(X_test)
        
        # إنشاء النموذج
        model = create_simple_model(X_train_scaled.shape[1])
        
        print("\nModel architecture:")
        model.summary()
        
        # callbacks
        callbacks = [
            tf.keras.callbacks.EarlyStopping(patience=15, restore_best_weights=True),
            tf.keras.callbacks.ReduceLROnPlateau(patience=10, factor=0.5)
        ]
        
        # التدريب
        print("\nStarting training...")
        history = model.fit(
            X_train_scaled, y_train,
            epochs=100,
            batch_size=16,
            validation_data=(X_test_scaled, y_test),
            callbacks=callbacks,
            verbose=1
        )
        
        # التقييم
        print("\n=== Model Evaluation ===")
        train_loss, train_accuracy, train_mse = model.evaluate(X_train_scaled, y_train, verbose=0)
        test_loss, test_accuracy, test_mse = model.evaluate(X_test_scaled, y_test, verbose=0)
        
        print(f"Train Accuracy: {train_accuracy:.4f}, MSE: {train_mse:.4f}")
        print(f"Test Accuracy:  {test_accuracy:.4f}, MSE: {test_mse:.4f}")
        
        # التنبؤات
        y_pred_proba = model.predict(X_test_scaled, verbose=0)
        y_pred = (y_pred_proba > 0.5).astype(int)
        
        print("\nClassification Report:")
        print(classification_report(y_test, y_pred))
        
        print("\nConfusion Matrix:")
        print(confusion_matrix(y_test, y_pred))
        
        # حفظ الموديل الجديد
        model.save('../models/diabetes_model_new.h5')
        joblib.dump(scaler, '../models/scaler_new.pkl')
        
        # حفظ معلومات الـ features
        features_info = {
            'feature_order': list(X_train.columns),
            'standard_features': list(X_train.columns)  # كل الـ features متstandardized
        }
        joblib.dump(features_info, '../models/features_info_new.pkl')
        
        print("\n✅ New model saved successfully!")
        
        return model, scaler
        
    except Exception as e:
        print(f"Error in retraining: {e}")
        return None, None

def test_new_model():
    """اختبار الموديل الجديد"""
    try:
        model = tf.keras.models.load_model('../models/diabetes_model_new.h5')
        scaler = joblib.load('../models/scaler_new.pkl')
        
        print("\n=== Testing New Model ===")
        
        test_cases = [
            [1, 89, 66, 23, 94, 28.1, 0.167, 21],  # غير مصاب
            [6, 148, 72, 35, 0, 33.6, 0.627, 50],  # مصاب
            [2, 100, 70, 25, 80, 25.0, 0.4, 35]    # غير مصاب
        ]
        
        for i, sample in enumerate(test_cases):
            sample_scaled = scaler.transform([sample])
            prediction = model.predict(sample_scaled, verbose=0)
            probability = float(prediction[0][0])
            
            print(f"Test {i+1}: {probability:.4f} -> {'Diabetic' if probability > 0.5 else 'Non-Diabetic'}")
            
    except Exception as e:
        print(f"Error testing new model: {e}")

if __name__ == "__main__":
    model, scaler = retrain_model()
    if model:
        test_new_model()