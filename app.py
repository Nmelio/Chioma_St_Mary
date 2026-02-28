from flask import Flask, request, jsonify, render_template
from flask_cors import CORS
import cv2
import numpy as np
import base64
from PIL import Image
import io
import os
from tensorflow.keras.applications.mobilenet_v2 import MobileNetV2, preprocess_input, decode_predictions
from tensorflow.keras.layers import Dense, GlobalAveragePooling2D, Dropout
from tensorflow.keras.models import Model
from tensorflow.keras.optimizers import Adam
import tensorflow as tf

app = Flask(__name__)
CORS(app)

# Age group definitions
AGE_GROUPS = {
    0: "Child (0-12)",
    1: "Teen (13-19)", 
    2: "Young Adult (20-39)",
    3: "Adult (40-59)",
    4: "Senior (60+)"
}

class AgeGroupClassifier:
    def __init__(self):
        self.model = None
        self.face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')
        self.load_model()
    
    def load_model(self):
        """Load or create the age group classification model"""
        try:
            # Try to load existing model
            self.model = tf.keras.models.load_model('models/age_classifier.h5')
            print("Model loaded successfully")
        except:
            print("No existing model found. Creating new model...")
            self.create_model()
    
    def create_model(self):
        """Create a new model using transfer learning"""
        base_model = MobileNetV2(weights='imagenet', include_top=False, input_shape=(224, 224, 3))
        
        # Freeze the base model
        base_model.trainable = False
        
        # Add custom layers
        x = base_model.output
        x = GlobalAveragePooling2D()(x)
        x = Dense(128, activation='relu')(x)
        x = Dropout(0.5)(x)
        predictions = Dense(5, activation='softmax')(x)  # 5 age groups
        
        self.model = Model(inputs=base_model.input, outputs=predictions)
        
        # Compile the model
        self.model.compile(optimizer=Adam(learning_rate=0.001),
                          loss='categorical_crossentropy',
                          metrics=['accuracy'])
        
        # Create models directory if it doesn't exist
        os.makedirs('models', exist_ok=True)
        self.model.save('models/age_classifier.h5')
        print("New model created and saved")
    
    def detect_face(self, image):
        """Detect face in the image"""
        gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
        faces = self.face_cascade.detectMultiScale(gray, 1.1, 4)
        
        if len(faces) == 0:
            return None
        
        # Return the largest face detected
        face = max(faces, key=lambda x: x[2] * x[3])
        x, y, w, h = face
        face_img = image[y:y+h, x:x+w]
        
        return face_img
    
    def preprocess_image(self, image):
        """Preprocess image for model prediction"""
        # Resize to 224x224
        image = cv2.resize(image, (224, 224))
        # Convert to RGB if needed
        if len(image.shape) == 3 and image.shape[2] == 3:
            image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        # Preprocess for MobileNetV2
        image = preprocess_input(image)
        # Add batch dimension
        image = np.expand_dims(image, axis=0)
        
        return image
    
    def predict_age_group(self, image):
        """Predict age group from image"""
        try:
            # Detect face
            face = self.detect_face(image)
            if face is None:
                return {"error": "No face detected in the image"}
            
            # Preprocess
            processed_image = self.preprocess_image(face)
            
            # Predict
            predictions = self.model.predict(processed_image)
            predicted_class = np.argmax(predictions[0])
            confidence = float(predictions[0][predicted_class])
            
            return {
                "age_group": AGE_GROUPS[predicted_class],
                "confidence": confidence,
                "class_id": int(predicted_class)
            }
            
        except Exception as e:
            return {"error": f"Prediction failed: {str(e)}"}

# Initialize classifier
classifier = AgeGroupClassifier()

@app.route('/')
def index():
    """Main page"""
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    """Handle image prediction"""
    try:
        data = request.json
        image_data = data['image']
        
        # Decode base64 image
        image_data = image_data.split(',')[1]  # Remove data:image/jpeg;base64, prefix
        image_bytes = base64.b64decode(image_data)
        image = Image.open(io.BytesIO(image_bytes))
        image_array = np.array(image)
        
        # Convert RGB to BGR for OpenCV
        if len(image_array.shape) == 3 and image_array.shape[2] == 3:
            image_array = cv2.cvtColor(image_array, cv2.COLOR_RGB2BGR)
        
        # Predict
        result = classifier.predict_age_group(image_array)
        
        return jsonify(result)
        
    except Exception as e:
        return jsonify({"error": f"Server error: {str(e)}"}), 500

@app.route('/upload', methods=['POST'])
def upload_file():
    """Handle file upload"""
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
        
        # Predict
        result = classifier.predict_age_group(image_array)
        
        return jsonify(result)
        
    except Exception as e:
        return jsonify({"error": f"Upload error: {str(e)}"}), 500

@app.route('/health')
def health():
    """Health check endpoint"""
    return jsonify({"status": "healthy", "model_loaded": classifier.model is not None})

if __name__ == '__main__':
    app.run(debug=True, host='0.0.0.0', port=5000)
