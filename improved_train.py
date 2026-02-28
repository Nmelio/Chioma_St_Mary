#!/usr/bin/env python3
"""
Improved training with better synthetic data that mimics real faces
"""

import tensorflow as tf
from tensorflow.keras.applications.mobilenet_v2 import MobileNetV2, preprocess_input
from tensorflow.keras.layers import Dense, GlobalAveragePooling2D, Dropout
from tensorflow.keras.models import Model
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.preprocessing.image import ImageDataGenerator
import numpy as np
import cv2
import os

class ImprovedTrainer:
    def __init__(self):
        self.age_groups = {
            'Child': (0, 12),
            'Teen': (13, 19),
            'Young Adult': (20, 39),
            'Adult': (40, 59),
            'Senior': (60, 120)
        }
        self.group_mapping = {name: idx for idx, name in enumerate(self.age_groups.keys())}
        
    def create_realistic_face(self, age_group, seed):
        """Create more realistic synthetic face images"""
        np.random.seed(seed)
        
        # Base skin tone variations
        skin_tones = [
            (255, 220, 177),  # Light
            (255, 178, 102),  # Medium
            (139, 69, 19),    # Dark
        ]
        base_color = skin_tones[seed % len(skin_tones)]
        
        # Create face with realistic features
        img = np.ones((224, 224, 3), dtype=np.uint8)
        img[:] = base_color
        
        center = (112, 112)
        
        # Age-specific face shape and features
        if age_group == 'Child':
            # Rounder, softer face
            cv2.ellipse(img, center, (65, 75), 0, 0, 360, (255, 200, 150), -1)
            # Larger eyes relative to face
            eye_y = center[1] - 25
            cv2.circle(img, (center[0] - 20, eye_y), 12, (50, 50, 50), -1)
            cv2.circle(img, (center[0] + 20, eye_y), 12, (50, 50, 50), -1)
            # Small nose
            cv2.ellipse(img, (center[0], center[1]), (6, 8), 0, 0, 180, (200, 180, 160), -1)
            # Small mouth
            cv2.ellipse(img, (center[0], center[1] + 25), (15, 8), 0, 0, 180, (150, 100, 100), 2)
            
        elif age_group == 'Teen':
            # More defined features
            cv2.ellipse(img, center, (70, 85), 0, 0, 360, (255, 210, 170), -1)
            eye_y = center[1] - 20
            cv2.circle(img, (center[0] - 25, eye_y), 10, (50, 50, 50), -1)
            cv2.circle(img, (center[0] + 25, eye_y), 10, (50, 50, 50), -1)
            cv2.ellipse(img, (center[0], center[1]), (8, 10), 0, 0, 180, (200, 180, 160), -1)
            cv2.ellipse(img, (center[0], center[1] + 30), (18, 10), 0, 0, 180, (120, 80, 80), 2)
            
        elif age_group == 'Young Adult':
            # Mature but youthful
            cv2.ellipse(img, center, (75, 90), 0, 0, 360, (255, 205, 165), -1)
            eye_y = center[1] - 18
            cv2.circle(img, (center[0] - 28, eye_y), 9, (40, 40, 40), -1)
            cv2.circle(img, (center[0] + 28, eye_y), 9, (40, 40, 40), -1)
            cv2.ellipse(img, (center[0], center[1]), (9, 12), 0, 0, 180, (190, 170, 150), -1)
            cv2.ellipse(img, (center[0], center[1] + 35), (20, 12), 0, 0, 180, (100, 60, 60), 2)
            
        elif age_group == 'Adult':
            # More defined, mature features
            cv2.ellipse(img, center, (75, 95), 0, 0, 360, (255, 200, 160), -1)
            eye_y = center[1] - 15
            cv2.circle(img, (center[0] - 30, eye_y), 8, (30, 30, 30), -1)
            cv2.circle(img, (center[0] + 30, eye_y), 8, (30, 30, 30), -1)
            cv2.ellipse(img, (center[0], center[1]), (10, 14), 0, 0, 180, (180, 160, 140), -1)
            cv2.ellipse(img, (center[0], center[1] + 40), (22, 14), 0, 0, 180, (80, 50, 50), 2)
            # Add some subtle lines
            cv2.line(img, (center[0] - 20, center[1] - 5), (center[0] + 20, center[1] - 5), (200, 180, 160), 1)
            
        elif age_group == 'Senior':
            # Aged features
            cv2.ellipse(img, center, (80, 100), 0, 0, 360, (255, 195, 155), -1)
            eye_y = center[1] - 12
            cv2.circle(img, (center[0] - 32, eye_y), 7, (20, 20, 20), -1)
            cv2.circle(img, (center[0] + 32, eye_y), 7, (20, 20, 20), -1)
            cv2.ellipse(img, (center[0], center[1]), (12, 16), 0, 0, 180, (170, 150, 130), -1)
            cv2.ellipse(img, (center[0], center[1] + 45), (25, 16), 0, 0, 180, (60, 40, 40), 2)
            # Add wrinkles
            for i in range(8):
                y = center[1] - 35 + i * 10
                x_offset = (i % 2) * 10 - 5
                cv2.line(img, (center[0] - 50 + x_offset, y), (center[0] + 50 + x_offset, y), (150, 130, 110), 1)
            # Crow's feet
            cv2.line(img, (center[0] - 40, eye_y), (center[0] - 25, eye_y - 10), (150, 130, 110), 1)
            cv2.line(img, (center[0] + 40, eye_y), (center[0] + 25, eye_y - 10), (150, 130, 110), 1)
        
        # Add hair (simplified)
        hair_color = (50, 40, 30) if age_group in ['Adult', 'Senior'] else (100, 80, 60)
        if age_group == 'Senior':
            hair_color = (200, 200, 200)  # Gray hair
        
        cv2.ellipse(img, (center[0], center[1] - 50), (85, 60), 0, 0, 180, hair_color, -1)
        
        # Add noise and texture for realism
        noise = np.random.normal(0, 5, img.shape).astype(np.uint8)
        img = cv2.add(img, noise)
        
        # Slight blur for softness
        img = cv2.GaussianBlur(img, (3, 3), 0)
        
        return img
    
    def create_improved_data(self):
        """Create better training data"""
        print("Creating improved training data...")
        
        data_dir = 'data/improved'
        os.makedirs(data_dir, exist_ok=True)
        
        for group_name in self.age_groups.keys():
            group_dir = os.path.join(data_dir, group_name)
            os.makedirs(group_dir, exist_ok=True)
            
            # Create 50 sample images per group for better training
            for i in range(50):
                img = self.create_realistic_face(group_name, i)
                filename = f"sample_{i}.jpg"
                filepath = os.path.join(group_dir, filename)
                cv2.imwrite(filepath, img)
        
        print(f"Improved data created in {data_dir}")
        return data_dir
    
    def create_model(self, num_classes=5):
        """Create improved model"""
        print("Creating improved model architecture...")
        
        base_model = MobileNetV2(
            weights='imagenet',
            include_top=False,
            input_shape=(224, 224, 3)
        )
        
        base_model.trainable = False
        
        x = base_model.output
        x = GlobalAveragePooling2D()(x)
        x = Dense(256, activation='relu')(x)
        x = Dropout(0.5)(x)
        x = Dense(128, activation='relu')(x)
        x = Dropout(0.3)(x)
        predictions = Dense(num_classes, activation='softmax')(x)
        
        model = Model(inputs=base_model.input, outputs=predictions)
        
        model.compile(
            optimizer=Adam(learning_rate=0.0005),  # Lower learning rate
            loss='categorical_crossentropy',
            metrics=['accuracy']
        )
        
        return model
    
    def train_model(self):
        """Train with improved data"""
        print("Starting improved training...")
        
        data_dir = self.create_improved_data()
        
        # Enhanced data augmentation
        train_datagen = ImageDataGenerator(
            preprocessing_function=preprocess_input,
            rotation_range=20,
            width_shift_range=0.15,
            height_shift_range=0.15,
            horizontal_flip=True,
            zoom_range=0.15,
            brightness_range=[0.8, 1.2],
            validation_split=0.2
        )
        
        train_generator = train_datagen.flow_from_directory(
            data_dir,
            target_size=(224, 224),
            batch_size=16,
            class_mode='categorical',
            subset='training',
            shuffle=True
        )
        
        validation_generator = train_datagen.flow_from_directory(
            data_dir,
            target_size=(224, 224),
            batch_size=16,
            class_mode='categorical',
            subset='validation',
            shuffle=False
        )
        
        model = self.create_model(num_classes=len(train_generator.class_indices))
        
        print("Training improved model...")
        history = model.fit(
            train_generator,
            validation_data=validation_generator,
            epochs=20,  # More epochs for better learning
            verbose=1
        )
        
        # Save the model
        os.makedirs('models', exist_ok=True)
        model.save('models/age_classifier.h5')
        
        # Save class indices
        import json
        with open('models/class_indices.json', 'w') as f:
            json.dump(train_generator.class_indices, f)
        
        print(f"Improved model saved to models/age_classifier.h5")
        print(f"Class indices: {train_generator.class_indices}")
        
        return model, history

def main():
    print("🚀 Improved Age Group Recognition Model Training")
    print("=" * 50)
    
    trainer = ImprovedTrainer()
    model, history = trainer.train_model()
    
    print("\n✅ Improved training completed!")
    print("📁 Model saved: models/age_classifier.h5")
    print("🔄 Restart your Flask app to use the new model")
    print("🌐 Then test at: http://localhost:5000")

if __name__ == "__main__":
    main()
