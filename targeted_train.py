#!/usr/bin/env python3
"""
Targeted training to fix specific age group classification issues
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

class TargetedTrainer:
    def __init__(self):
        self.age_groups = {
            'Child': (0, 12),
            'Teen': (13, 19),
            'Young Adult': (20, 39),
            'Adult': (40, 59),
            'Senior': (60, 120)
        }
        
    def create_age_specific_features(self, age_group, seed):
        """Create images with very distinctive age-specific features"""
        np.random.seed(seed)
        
        # Base canvas
        img = np.ones((224, 224, 3), dtype=np.uint8) * 200
        
        center = (112, 112)
        
        if age_group == 'Child':
            # CHILD: Very round face, large eyes, small nose/mouth
            # Round face shape
            cv2.ellipse(img, center, (70, 80), 0, 0, 360, (255, 230, 200), -1)
            
            # Very large eyes (dominant feature)
            eye_y = center[1] - 25
            cv2.circle(img, (center[0] - 22, eye_y), 15, (20, 20, 20), -1)  # Large left eye
            cv2.circle(img, (center[0] + 22, eye_y), 15, (20, 20, 20), -1)  # Large right eye
            cv2.circle(img, (center[0] - 22, eye_y), 8, (100, 100, 255), -1)  # Blue iris
            cv2.circle(img, (center[0] + 22, eye_y), 8, (100, 100, 255), -1)
            
            # Very small nose
            cv2.ellipse(img, (center[0], center[1]), (5, 7), 0, 0, 180, (220, 200, 180), -1)
            
            # Small mouth
            cv2.ellipse(img, (center[0], center[1] + 25), (12, 6), 0, 0, 180, (200, 150, 150), 2)
            
            # Rosy cheeks
            cv2.circle(img, (center[0] - 40, center[1]), 15, (255, 200, 200), -1)
            cv2.circle(img, (center[0] + 40, center[1]), 15, (255, 200, 200), -1)
            
        elif age_group == 'Teen':
            # TEEN: Angular features, developing face structure, acne spots
            # More angular face
            points = np.array([
                [center[0] - 60, center[1] - 40],
                [center[0] + 60, center[1] - 40],
                [center[0] + 70, center[1] + 60],
                [center[0] - 70, center[1] + 60]
            ], np.int32)
            cv2.fillPoly(img, [points], (255, 220, 190))
            
            # Medium eyes
            eye_y = center[1] - 20
            cv2.ellipse(img, (center[0] - 25, eye_y), (10, 12), 0, 0, 360, (30, 30, 30), -1)
            cv2.ellipse(img, (center[0] + 25, eye_y), (10, 12), 0, 0, 360, (30, 30, 30), -1)
            
            # Developing nose
            cv2.ellipse(img, (center[0], center[1]), (8, 12), 0, 0, 180, (210, 190, 170), -1)
            
            # Medium mouth
            cv2.ellipse(img, (center[0], center[1] + 35), (18, 10), 0, 0, 180, (180, 120, 120), 2)
            
            # Add acne spots (teen characteristic)
            for _ in range(8):
                spot_x = center[0] + np.random.randint(-50, 50)
                spot_y = center[1] + np.random.randint(-30, 40)
                cv2.circle(img, (spot_x, spot_y), 2, (200, 100, 100), -1)
            
        elif age_group == 'Young Adult':
            # YOUNG ADULT: Defined features, smooth skin
            cv2.ellipse(img, center, (75, 90), 0, 0, 360, (255, 210, 180), -1)
            
            # Defined eyes
            eye_y = center[1] - 18
            cv2.ellipse(img, (center[0] - 28, eye_y), (9, 11), 0, 0, 360, (25, 25, 25), -1)
            cv2.ellipse(img, (center[0] + 28, eye_y), (9, 11), 0, 0, 360, (25, 25, 25), -1)
            
            # Defined nose
            cv2.ellipse(img, (center[0], center[1]), (10, 14), 0, 0, 180, (200, 180, 160), -1)
            
            # Defined mouth
            cv2.ellipse(img, (center[0], center[1] + 38), (20, 12), 0, 0, 180, (160, 100, 100), 2)
            
        elif age_group == 'Adult':
            # ADULT: Mature features, some lines, stronger jaw
            cv2.ellipse(img, center, (78, 95), 0, 0, 360, (255, 200, 170), -1)
            
            # Slightly smaller eyes (age effect)
            eye_y = center[1] - 15
            cv2.ellipse(img, (center[0] - 30, eye_y), (8, 10), 0, 0, 360, (20, 20, 20), -1)
            cv2.ellipse(img, (center[0] + 30, eye_y), (8, 10), 0, 0, 360, (20, 20, 20), -1)
            
            # Stronger nose
            cv2.ellipse(img, (center[0], center[1]), (11, 15), 0, 0, 180, (190, 170, 150), -1)
            
            # Lines around eyes
            cv2.line(img, (center[0] - 40, eye_y), (center[0] - 15, eye_y), (180, 160, 140), 1)
            cv2.line(img, (center[0] + 15, eye_y), (center[0] + 40, eye_y), (180, 160, 140), 1)
            
            # Mouth
            cv2.ellipse(img, (center[0], center[1] + 42), (22, 14), 0, 0, 180, (140, 80, 80), 2)
            
        elif age_group == 'Senior':
            # SENIOR: Wrinkles, gray hair, sagging features, age spots
            # Sagging face shape
            cv2.ellipse(img, center, (85, 105), 0, 0, 360, (255, 195, 165), -1)
            
            # Smaller, more wrinkled eyes
            eye_y = center[1] - 12
            cv2.ellipse(img, (center[0] - 32, eye_y), (7, 9), 0, 0, 360, (15, 15, 15), -1)
            cv2.ellipse(img, (center[0] + 32, eye_y), (7, 9), 0, 0, 360, (15, 15, 15), -1)
            
            # Many wrinkles
            # Forehead lines
            for i in range(6):
                y = center[1] - 50 + i * 8
                cv2.line(img, (center[0] - 40, y), (center[0] + 40, y), (150, 130, 110), 2)
            
            # Crow's feet
            cv2.line(img, (center[0] - 45, eye_y), (center[0] - 25, eye_y - 10), (150, 130, 110), 2)
            cv2.line(img, (center[0] + 45, eye_y), (center[0] + 25, eye_y - 10), (150, 130, 110), 2)
            
            # Nasolabial folds
            cv2.line(img, (center[0] - 15, center[1]), (center[0] - 25, center[1] + 30), (150, 130, 110), 2)
            cv2.line(img, (center[0] + 15, center[1]), (center[0] + 25, center[1] + 30), (150, 130, 110), 2)
            
            # Age spots
            for _ in range(12):
                spot_x = center[0] + np.random.randint(-60, 60)
                spot_y = center[1] + np.random.randint(-40, 50)
                cv2.circle(img, (spot_x, spot_y), 3, (180, 140, 100), -1)
            
            # Gray hair
            cv2.ellipse(img, (center[0], center[1] - 60), (90, 70), 0, 0, 180, (220, 220, 220), -1)
        
        # Add realistic texture
        noise = np.random.normal(0, 3, img.shape).astype(np.uint8)
        img = cv2.add(img, noise)
        
        return img
    
    def create_targeted_data(self):
        """Create highly distinctive training data"""
        print("Creating targeted training data with distinctive features...")
        
        data_dir = 'data/targeted'
        os.makedirs(data_dir, exist_ok=True)
        
        for group_name in self.age_groups.keys():
            group_dir = os.path.join(data_dir, group_name)
            os.makedirs(group_dir, exist_ok=True)
            
            # Create 60 distinctive images per group
            for i in range(60):
                img = self.create_age_specific_features(group_name, i)
                filename = f"targeted_{i}.jpg"
                filepath = os.path.join(group_dir, filename)
                cv2.imwrite(filepath, img)
        
        print(f"Targeted data created in {data_dir}")
        return data_dir
    
    def create_enhanced_model(self, num_classes=5):
        """Create model with better architecture for age classification"""
        print("Creating enhanced model...")
        
        base_model = MobileNetV2(
            weights='imagenet',
            include_top=False,
            input_shape=(224, 224, 3)
        )
        
        # Fine-tune more layers
        base_model.trainable = False
        
        x = base_model.output
        x = GlobalAveragePooling2D()(x)
        x = Dense(512, activation='relu')(x)
        x = Dropout(0.6)(x)
        x = Dense(256, activation='relu')(x)
        x = Dropout(0.4)(x)
        x = Dense(128, activation='relu')(x)
        x = Dropout(0.3)(x)
        predictions = Dense(num_classes, activation='softmax')(x)
        
        model = Model(inputs=base_model.input, outputs=predictions)
        
        model.compile(
            optimizer=Adam(learning_rate=0.0003),
            loss='categorical_crossentropy',
            metrics=['accuracy']
        )
        
        return model
    
    def train_model(self):
        """Train with targeted data"""
        print("Starting targeted training...")
        
        data_dir = self.create_targeted_data()
        
        # Aggressive data augmentation
        train_datagen = ImageDataGenerator(
            preprocessing_function=preprocess_input,
            rotation_range=25,
            width_shift_range=0.2,
            height_shift_range=0.2,
            horizontal_flip=True,
            zoom_range=0.2,
            brightness_range=[0.7, 1.3],
            shear_range=0.1,
            validation_split=0.15
        )
        
        train_generator = train_datagen.flow_from_directory(
            data_dir,
            target_size=(224, 224),
            batch_size=20,
            class_mode='categorical',
            subset='training',
            shuffle=True
        )
        
        validation_generator = train_datagen.flow_from_directory(
            data_dir,
            target_size=(224, 224),
            batch_size=20,
            class_mode='categorical',
            subset='validation',
            shuffle=False
        )
        
        model = self.create_enhanced_model(num_classes=len(train_generator.class_indices))
        
        print("Training targeted model...")
        history = model.fit(
            train_generator,
            validation_data=validation_generator,
            epochs=30,  # More epochs for better learning
            verbose=1
        )
        
        # Save the model
        os.makedirs('models', exist_ok=True)
        model.save('models/age_classifier.h5')
        
        # Save class indices
        import json
        with open('models/class_indices.json', 'w') as f:
            json.dump(train_generator.class_indices, f)
        
        print(f"Targeted model saved to models/age_classifier.h5")
        print(f"Class indices: {train_generator.class_indices}")
        
        return model, history

def main():
    print("🎯 Targeted Age Group Recognition Training")
    print("=" * 50)
    print("Fixing classification for: Child, Teen, Senior")
    print("=" * 50)
    
    trainer = TargetedTrainer()
    model, history = trainer.train_model()
    
    print("\n✅ Targeted training completed!")
    print("📁 Model saved: models/age_classifier.h5")
    print("🔄 Restart your Flask app to use the new model")
    print("🌐 Test with real images at: http://localhost:5000")

if __name__ == "__main__":
    main()
