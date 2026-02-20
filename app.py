from flask import Flask, render_template, request, jsonify
import os
import numpy as np
import librosa
from werkzeug.utils import secure_filename
import tensorflow as tf
from tensorflow import keras

app = Flask(__name__)
app.config['UPLOAD_FOLDER'] = 'uploads'
app.config['MAX_CONTENT_LENGTH'] = 16 * 1024 * 1024

os.makedirs(app.config['UPLOAD_FOLDER'], exist_ok=True)

# Load model with proper error handling
MODEL_PATH = 'urban_sound_model.h5'
print(f"Loading model from {MODEL_PATH}...")
try:
    model = keras.models.load_model(MODEL_PATH, compile=False)
    model.compile(optimizer='adam', loss='sparse_categorical_crossentropy', metrics=['accuracy'])
    print("✅ Model loaded successfully!")
except Exception as e:
    print(f"❌ Error loading model: {e}")
    print("Trying augmented model...")
    MODEL_PATH = 'urban_sound_model_augmented.h5'
    model = keras.models.load_model(MODEL_PATH, compile=False)
    model.compile(optimizer='adam', loss='sparse_categorical_crossentropy', metrics=['accuracy'])
    print("✅ Augmented model loaded successfully!")

CLASS_LABELS = [
    'Air Conditioner',
    'Car Horn',
    'Children Playing',
    'Dog bark',
    'Drilling',
    'Engine Idling',
    'Gun Shot',
    'Jackhammer',
    'Siren',
    'Street Music'
]

# Violence-related sound classes
VIOLENT_CLASSES = ['Gun Shot']
HIGH_ALERT_CLASSES = ['Siren', 'Children Playing']


def extract_features(audio_path):
    """Extract features from audio file"""
    audio, sr = librosa.load(audio_path, duration=4.0, sr=22050)
    mel_spec = librosa.feature.melspectrogram(y=audio, sr=sr, n_mels=128)
    mel_spec_db = librosa.power_to_db(mel_spec, ref=np.max)
    features = np.mean(mel_spec_db, axis=1)
    return features.reshape(16, 8, 1)


@app.route('/')
def index():
    return render_template('index.html')


@app.route('/predict', methods=['POST'])
def predict():
    try:
        if 'audio_file' not in request.files:
            return jsonify({'error': 'No file uploaded'}), 400
        
        file = request.files['audio_file']
        if file.filename == '':
            return jsonify({'error': 'No file selected'}), 400
        
        # Save file
        filename = secure_filename(file.filename)
        filepath = os.path.join(app.config['UPLOAD_FOLDER'], filename)
        file.save(filepath)
        
        # Extract features and predict
        features = extract_features(filepath)
        features = np.expand_dims(features, axis=0)
        predictions = model.predict(features, verbose=0)
        
        # Get top 3 predictions
        top_3_indices = np.argsort(predictions[0])[-3:][::-1]
        top_3_predictions = [
            {
                'class': CLASS_LABELS[idx],
                'confidence': float(predictions[0][idx]) * 100
            }
            for idx in top_3_indices
        ]
        
        # Get primary prediction
        predicted_class_id = top_3_indices[0]
        predicted_class = CLASS_LABELS[predicted_class_id]
        confidence = float(predictions[0][predicted_class_id]) * 100
        
        # Determine if violence is detected
        is_violent = predicted_class in VIOLENT_CLASSES
        high_alert = predicted_class in HIGH_ALERT_CLASSES
        
        # Log violence detection
        if is_violent:
            print(f"🚨 VIOLENCE DETECTED: {predicted_class} ({confidence:.2f}%)")
        
        # Clean up
        os.remove(filepath)
        
        return jsonify({
            'predicted_class': predicted_class,
            'confidence': round(confidence, 2),
            'is_violent': is_violent,
            'high_alert': high_alert,
            'top_3_predictions': top_3_predictions
        })
        
    except Exception as e:
        return jsonify({'error': str(e)}), 500


if __name__ == '__main__':
    print("="*60)
    print("🚨 Violence Detection System - Audio Classifier")
    print("="*60)
    print("Server: http://localhost:8080")
    print("="*60)
    app.run(host='0.0.0.0', port=8080, debug=False)
