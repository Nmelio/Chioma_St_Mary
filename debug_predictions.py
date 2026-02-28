#!/usr/bin/env python3
"""
Debug script to check what's happening with predictions
"""

import cv2
import numpy as np
import base64
from PIL import Image
import io
import tensorflow as tf
import json
import os

class PredictionDebugger:
    def __init__(self):
        self.model = None
        self.face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')
        self.load_model()
        
        # Age groups from class indices
        self.age_groups = {0: "Adult", 1: "Child", 2: "Senior", 3: "Teen", 4: "Young Adult"}
    
    def load_model(self):
        """Load the trained model"""
        try:
            self.model = tf.keras.models.load_model('models/age_classifier.h5')
            print("✅ Model loaded successfully")
        except Exception as e:
            print(f"❌ Model loading failed: {e}")
    
    def create_test_image(self, face_type="adult"):
        """Create a better test image with clear face features"""
        img = np.ones((224, 224, 3), dtype=np.uint8) * 128  # Gray background
        
        # Draw a more realistic face structure
        center = (112, 112)
        
        # Face outline
        cv2.ellipse(img, center, (70, 90), 0, 0, 360, (200, 180, 160), -1)
        
        # Eyes
        eye_y = center[1] - 20
        cv2.circle(img, (center[0] - 25, eye_y), 8, (50, 50, 50), -1)
        cv2.circle(img, (center[0] + 25, eye_y), 8, (50, 50, 50), -1)
        
        # Nose
        cv2.ellipse(img, (center[0], center[1]), (8, 12), 0, 0, 180, (180, 160, 140), -1)
        
        # Mouth
        cv2.ellipse(img, (center[0], center[1] + 30), (20, 10), 0, 0, 180, (100, 50, 50), 2)
        
        # Age-specific features
        if face_type == "child":
            # Rounder face, smaller features
            cv2.ellipse(img, center, (60, 70), 0, 0, 360, (220, 200, 180), -1)
        elif face_type == "senior":
            # Add wrinkles
            for i in range(5):
                y = center[1] - 30 + i * 15
                cv2.line(img, (center[0] - 40, y), (center[0] + 40, y), (150, 150, 150), 1)
        
        return img
    
    def detect_face(self, image):
        """Detect face in the image"""
        gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
        faces = self.face_cascade.detectMultiScale(gray, 1.1, 4)
        
        print(f"🔍 Faces detected: {len(faces)}")
        
        if len(faces) == 0:
            print("❌ No face detected - using full image")
            return image
        
        # Return the largest face detected
        face = max(faces, key=lambda x: x[2] * x[3])
        x, y, w, h = face
        face_img = image[y:y+h, x:x+w]
        
        print(f"✅ Face found at ({x}, {y}, {w}, {h})")
        return face_img
    
    def preprocess_image(self, image):
        """Preprocess image for model prediction"""
        # Resize to 224x224
        image = cv2.resize(image, (224, 224))
        # Convert to RGB if needed
        if len(image.shape) == 3 and image.shape[2] == 3:
            image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        # Preprocess for MobileNetV2
        from tensorflow.keras.applications.mobilenet_v2 import preprocess_input
        image = preprocess_input(image)
        # Add batch dimension
        image = np.expand_dims(image, axis=0)
        
        return image
    
    def test_prediction(self, face_type="adult"):
        """Test prediction with a specific face type"""
        print(f"\n🧪 Testing {face_type} face...")
        
        # Create test image
        test_image = self.create_test_image(face_type)
        
        # Detect face
        face = self.detect_face(test_image)
        
        # Preprocess
        processed_image = self.preprocess_image(face)
        
        # Predict
        if self.model is not None:
            predictions = self.model.predict(processed_image, verbose=0)
            predicted_class = np.argmax(predictions[0])
            confidence = float(predictions[0][predicted_class])
            
            print(f"🎯 Prediction: {self.age_groups[predicted_class]}")
            print(f"📊 Confidence: {confidence:.2f}")
            print(f"📈 All predictions: {predictions[0]}")
            
            return {
                "predicted": self.age_groups[predicted_class],
                "confidence": confidence,
                "all_probs": predictions[0].tolist()
            }
        else:
            print("❌ No model available for prediction")
            return None
    
    def test_all_faces(self):
        """Test all face types"""
        print("🔬 Testing All Face Types")
        print("=" * 40)
        
        face_types = ["child", "teen", "adult", "senior"]
        results = {}
        
        for face_type in face_types:
            results[face_type] = self.test_prediction(face_type)
        
        print("\n📊 Summary:")
        print("-" * 20)
        for face_type, result in results.items():
            if result:
                print(f"{face_type.capitalize():8} → {result['predicted']:12} ({result['confidence']:.2f})")
        
        return results

def main():
    """Main debug function"""
    print("🐛 Age Group Recognition - Prediction Debugger")
    print("=" * 50)
    
    debugger = PredictionDebugger()
    results = debugger.test_all_faces()
    
    print("\n🔍 Analysis:")
    if debugger.model is None:
        print("❌ Model not loaded - check models/age_classifier.h5")
    else:
        print("✅ Model loaded successfully")
        
        # Check if predictions are varied
        predictions = [r['predicted'] for r in results.values() if r]
        unique_predictions = set(predictions)
        
        if len(unique_predictions) == 1:
            print(f"⚠️  All predictions are the same: {list(unique_predictions)[0]}")
            print("🔧 Model needs better training or data")
        else:
            print(f"✅ Model shows varied predictions: {unique_predictions}")

if __name__ == "__main__":
    main()
