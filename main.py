import os
import numpy as np
from flask import Flask, request, jsonify
from flask_cors import CORS
from werkzeug.utils import secure_filename
from PIL import Image
import io
import tensorflow as tf
from tensorflow import keras
from dotenv import load_dotenv

# Load environment variables
load_dotenv()

# Initialize Flask app
app = Flask(__name__)
CORS(app)

# Configuration
app.config['UPLOAD_FOLDER'] = 'uploads'
app.config['MAX_CONTENT_LENGTH'] = 10 * 1024 * 1024  # 10MB
ALLOWED_EXTENSIONS = {'jpg', 'jpeg', 'png', 'JPG', 'PNG'}
MODEL_PATH = os.getenv('MODEL_PATH', 'models/batik_classifier.keras')
PORT = int(os.getenv('PORT', 5000))

# Create upload folder
os.makedirs(app.config['UPLOAD_FOLDER'], exist_ok=True)

# ==================== Load Model ====================
print("🔄 Loading model...")
try:
    model = keras.models.load_model(MODEL_PATH)
    print("✅ Model berhasil dimuat!")
    MODEL_INFO = {
        'loaded': True,
        'path': MODEL_PATH,
        'input_shape': model.input_shape
    }
except Exception as e:
    print(f"❌ Error load model: {e}")
    model = None
    MODEL_INFO = {'loaded': False, 'error': str(e)}

# Class labels (sesuaikan dengan model Anda)
CLASS_LABELS = [
    'Batik Cap Asem Arang',
    'Batik Cap Asem Sinom',
    'Batik Cap Asem Warak',
    'Batik Cap Blekok',
    'Batik Cap Blekok Warak',
    'Batik Cap Gambang Semarangan',
    'Batik Cap Kembang Sepatu',
    'Batik Cap Semarangan',
    'Batik Cap Tugu Muda',
    'Batik Cap Warak Beras Utah',
]

# ==================== Utility Functions ====================

def allowed_file(filename):
    return '.' in filename and filename.rsplit('.', 1).lower() in ALLOWED_EXTENSIONS

def preprocess_image(image_path, target_size=(224, 224)):
    """Preprocess image untuk model"""
    try:
        img = Image.open(image_path).convert('RGB')
        img = img.resize(target_size, Image.Resampling.LANCZOS)
        img_array = np.array(img) / 255.0  # Normalize
        return np.expand_dims(img_array, axis=0)  # Add batch dimension
    except Exception as e:
        raise ValueError(f"Error preprocess: {str(e)}")

# ==================== Routes ====================

@app.route('/', methods=['GET'])
def home():
    return jsonify({
        'status': 'running',
        'app': 'BatikScan Backend',
        'model': MODEL_INFO,
        'total_classes': len(CLASS_LABELS)
    }), 200

@app.route('/api/health', methods=['GET'])
def health():
    return jsonify({'status': 'ok', 'model_loaded': model is not None}), 200

@app.route('/api/classes', methods=['GET'])
def get_classes():
    return jsonify({
        'classes': CLASS_LABELS,
        'total': len(CLASS_LABELS)
    }), 200

@app.route('/api/predict', methods=['POST'])
def predict():
    """Main prediction endpoint"""
    try:
        if model is None:
            return jsonify({'error': 'Model belum dimuat'}), 500

        # Validasi request
        if 'image' not in request.files:
            return jsonify({'error': 'Tidak ada file image'}), 400

        file = request.files['image']
        
        if file.filename == '':
            return jsonify({'error': 'File belum dipilih'}), 400

        if not allowed_file(file.filename):
            return jsonify({'error': 'Format file tidak didukung (jpg/png only)'}), 400

        # Save file
        filename = secure_filename(file.filename)
        filepath = os.path.join(app.config['UPLOAD_FOLDER'], filename)
        file.save(filepath)

        # Preprocess & predict
        img_array = preprocess_image(filepath)
        predictions = model.predict(img_array, verbose=0)
        predicted_class_idx = np.argmax(predictions)
        confidence = float(predictions[predicted_class_idx])

        # Response
        response = {
            'success': True,
            'class': CLASS_LABELS[predicted_class_idx],
            'class_index': int(predicted_class_idx),
            'confidence': round(confidence, 4),
            'all_predictions': {
                CLASS_LABELS[i]: round(float(predictions[i]), 4)
                for i in range(len(CLASS_LABELS))
            }
        }

        # Cleanup
        if os.path.exists(filepath):
            os.remove(filepath)

        return jsonify(response), 200

    except Exception as e:
        print(f"❌ Prediction error: {e}")
        return jsonify({'error': f'Prediction failed: {str(e)}'}), 500

@app.errorhandler(413)
def too_large(e):
    return jsonify({'error': 'File terlalu besar (max 10MB)'}), 413

@app.errorhandler(404)
def not_found(e):
    return jsonify({'error': 'Endpoint tidak ditemukan'}), 404

@app.errorhandler(500)
def internal_error(e):
    return jsonify({'error': 'Server error'}), 500

# ==================== Main ====================

if __name__ == '__main__':
    print(f"""
    ╔══════════════════════════════════════╗
    ║    🎨 BatikScan Backend Server 🎨    ║
    ║    Running on http://localhost:{PORT}   ║
    ╚══════════════════════════════════════╝
    """)
    
    # PENTING: Untuk development lokal, gunakan Flask built-in server
    app.run(host='0.0.0.0', port=PORT, debug=True)
