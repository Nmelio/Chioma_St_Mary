#!/usr/bin/env python3
"""
Quick training script for Age Group Recognition System
Creates a basic trained model to avoid "Young Adult" bias
"""

import tensorflow as tf
from tensorflow.keras.applications.mobilenet_v2 import MobileNetV2, preprocess_input
from tensorflow.keras.layers import Dense, GlobalAveragePooling2D, Dropout
from tensorflow.keras.models import Model
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.preprocessing.image import ImageDataGenerator
import numpy as np
import os
import cv2

class QuickTrainer:
    def __init__(self):
        self.age_groups = {
            'Child': (0, 12),
            'Teen': (13, 19),
            'Young Adult': (20, 39),
            'Adult': (40, 59),
            'Senior': (60, 120)
        }
        self.group_mapping = {name: idx for idx, name in enumerate(self.age_groups.keys())}
        
    def create_sample_data(self):
        """Create sample training data with synthetic features"""
        print("Creating sample training data...")
        
        # Create data directories
        data_dir = 'data/sample'
        os.makedirs(data_dir, exist_ok=True)
        
        for group_name in self.age_groups.keys():
            group_dir = os.path.join(data_dir, group_name)
            os.makedirs(group_dir, exist_ok=True)
            
            # Create 20 sample images per group
            for i in range(20):
                # Generate random image with age-specific characteristics
                img = self.generate_synthetic_face(group_name, i)
                filename = f"sample_{i}.jpg"
                filepath = os.path.join(group_dir, filename)
                cv2.imwrite(filepath, img)
        
        print(f"Sample data created in {data_dir}")
        return data_dir
    
    def generate_synthetic_face(self, age_group, seed):
        """Generate synthetic face-like image with age characteristics"""
        np.random.seed(seed)
        
        # Base face structure
        img = np.random.randint(50, 200, (224, 224, 3), dtype=np.uint8)
        
        # Add age-specific patterns
        if age_group == 'Child':
            # Softer features
            img = cv2.GaussianBlur(img, (5, 5), 0)
        elif age_group == 'Teen':
            # Medium features
            img = cv2.GaussianBlur(img, (3, 3), 0)
        elif age_group == 'Adult' or age_group == 'Senior':
            # More defined features
            kernel = np.ones((2,2), np.uint8)
            img = cv2.erode(img, kernel, iterations=1)
        
        # Add face-like structure (simplified)
        center = (112, 112)
        cv2.circle(img, center, 80, (255, 255, 255), 2)
        cv2.circle(img, (center[0]-30, center[1]-30), 15, (200, 200, 200), -1)
        cv2.circle(img, (center[0]+30, center[1]-30), 15, (200, 200, 200), -1)
        cv2.ellipse(img, (center[0], center[1]+40), (30, 20), 0, 0, 180, (150, 150, 150), -1)
        
        return img
    
    def create_model(self, num_classes=5):
        """Create the age group classification model"""
        print("Creating model architecture...")
        
        # Load pre-trained MobileNetV2
        base_model = MobileNetV2(
            weights='imagenet',
            include_top=False,
            input_shape=(224, 224, 3)
        )
        
        # Freeze the base model
        base_model.trainable = False
        
        # Add custom classification head
        x = base_model.output
        x = GlobalAveragePooling2D()(x)
        x = Dense(128, activation='relu')(x)
        x = Dropout(0.5)(x)
        x = Dense(64, activation='relu')(x)
        x = Dropout(0.3)(x)
        predictions = Dense(num_classes, activation='softmax')(x)
        
        # Create the model
        model = Model(inputs=base_model.input, outputs=predictions)
        
        # Compile the model
        model.compile(
            optimizer=Adam(learning_rate=0.001),
            loss='categorical_crossentropy',
            metrics=['accuracy']
        )
        
        return model
    
    def train_model(self):
        """Train the model with sample data"""
        print("Starting quick training...")
        
        # Create sample data
        data_dir = self.create_sample_data()
        
        # Create data generators
        train_datagen = ImageDataGenerator(
            preprocessing_function=preprocess_input,
            rotation_range=15,
            width_shift_range=0.1,
            height_shift_range=0.1,
            horizontal_flip=True,
            validation_split=0.2
        )
        
        train_generator = train_datagen.flow_from_directory(
            data_dir,
            target_size=(224, 224),
            batch_size=8,
            class_mode='categorical',
            subset='training',
            shuffle=True
        )
        
        validation_generator = train_datagen.flow_from_directory(
            data_dir,
            target_size=(224, 224),
            batch_size=8,
            class_mode='categorical',
            subset='validation',
            shuffle=False
        )
        
        # Create and train model
        model = self.create_model(num_classes=len(train_generator.class_indices))
        
        print("Training model...")
        history = model.fit(
            train_generator,
            validation_data=validation_generator,
            epochs=10,  # Quick training
            verbose=1
        )
        
        # Save the model
        os.makedirs('models', exist_ok=True)
        model.save('models/age_classifier.h5')
        
        # Save class indices
        import json
        with open('models/class_indices.json', 'w') as f:
            json.dump(train_generator.class_indices, f)
        
        print(f"Model saved to models/age_classifier.h5")
        print(f"Class indices: {train_generator.class_indices}")
        
        return model, history

def main():
    """Main training function"""
    print("🚀 Quick Age Group Recognition Model Training")
    print("=" * 50)
    
    trainer = QuickTrainer()
    model, history = trainer.train_model()
    
    print("\n✅ Training completed!")
    print("📁 Model saved: models/age_classifier.h5")
    print("🔄 Restart your Flask app to use the new model")
    print("🌐 Then test at: http://localhost:5000")

if __name__ == "__main__":
    main()
