from flask import Flask, request, jsonify, render_template
from flask_cors import CORS
import cv2
import numpy as np
import base64
from PIL import Image
import io
import os
from balanced_predict import BalancedAgePredictor

app = Flask(__name__)
CORS(app)

# Initialize balanced predictor
predictor = BalancedAgePredictor()

@app.route('/')
def index():
    """Main page"""
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    """Handle image prediction with balanced logic"""
    try:
        data = request.json
        image_data = data['image']
        
        # Decode base64 image
        image_data = image_data.split(',')[1]
        image_bytes = base64.b64decode(image_data)
        image = Image.open(io.BytesIO(image_bytes))
        image_array = np.array(image)
        
        # Convert RGB to BGR for OpenCV
        if len(image_array.shape) == 3 and image_array.shape[2] == 3:
            image_array = cv2.cvtColor(image_array, cv2.COLOR_RGB2BGR)
        
        # Detect face
        gray = cv2.cvtColor(image_array, cv2.COLOR_BGR2GRAY)
        faces = predictor.face_cascade.detectMultiScale(gray, 1.1, 4)
        
        if len(faces) > 0:
            # Use largest face
            face = max(faces, key=lambda x: x[2] * x[3])
            x, y, w, h = face
            face_img = image_array[y:y+h, x:x+w]
        else:
            # Use full image if no face detected
            face_img = image_array
        
        # Resize to model input size
        face_img = cv2.resize(face_img, (64, 64))
        
        # Normalize
        face_img = face_img.astype('float32') / 255.0
        face_img = np.expand_dims(face_img, axis=0)
        
        # Predict using balanced logic
        result = predictor.predict_balanced(face_img)
        
        return jsonify(result)
        
    except Exception as e:
        return jsonify({"error": f"Prediction failed: {str(e)}"}), 500

@app.route('/upload', methods=['POST'])
def upload_file():
    """Handle file upload with balanced logic"""
    try:
        if 'file' not in request.files:
            return jsonify({"error": "No file provided"}), 400
        
        file = request.files['file']
        if file.filename == '':
            return jsonify({"error": "No file selected"}), 400
        
        # Read image
        image_bytes = file.read()
        image = Image.open(io.BytesIO(image_bytes))
        image_array = np.array(image)
        
        # Convert RGB to BGR for OpenCV
        if len(image_array.shape) == 3 and image_array.shape[2] == 3:
            image_array = cv2.cvtColor(image_array, cv2.COLOR_RGB2BGR)
        
        # Detect face
        gray = cv2.cvtColor(image_array, cv2.COLOR_BGR2GRAY)
        faces = predictor.face_cascade.detectMultiScale(gray, 1.1, 4)
        
        if len(faces) > 0:
            # Use largest face
            face = max(faces, key=lambda x: x[2] * x[3])
            x, y, w, h = face
            face_img = image_array[y:y+h, x:x+w]
        else:
            # Use full image if no face detected
            face_img = image_array
        
        # Resize to model input size
        face_img = cv2.resize(face_img, (64, 64))
        
        # Normalize
        face_img = face_img.astype('float32') / 255.0
        face_img = np.expand_dims(face_img, axis=0)
        
        # Predict using balanced logic
        result = predictor.predict_balanced(face_img)
        
        return jsonify(result)
        
    except Exception as e:
        return jsonify({"error": f"Upload error: {str(e)}"}), 500

@app.route('/health')
def health():
    """Health check endpoint"""
    return jsonify({
        "status": "healthy", 
        "model_loaded": predictor.model is not None,
        "model_type": "Balanced Age Recognition"
    })

if __name__ == '__main__':
    app.run(debug=True, host='0.0.0.0', port=5000)
