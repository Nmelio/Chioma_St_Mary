import tensorflow as tf
from tensorflow.keras.applications.mobilenet_v2 import MobileNetV2, preprocess_input
from tensorflow.keras.layers import Dense, GlobalAveragePooling2D, Dropout
from tensorflow.keras.models import Model
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.callbacks import ModelCheckpoint, EarlyStopping, ReduceLROnPlateau
import numpy as np
import cv2
import os
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, confusion_matrix
import matplotlib.pyplot as plt
import seaborn as sns
from datasets import load_dataset
import warnings
warnings.filterwarnings('ignore')

class AgeGroupTrainer:
    def __init__(self):
        self.age_groups = {
            'Child': (0, 12),
            'Teen': (13, 19),
            'Young Adult': (20, 39),
            'Adult': (40, 59),
            'Senior': (60, 120)
        }
        self.group_mapping = {name: idx for idx, name in enumerate(self.age_groups.keys())}
        self.model = None
        self.data_dir = 'data'
        self.models_dir = 'models'
        
        # Create directories
        os.makedirs(self.data_dir, exist_ok=True)
        os.makedirs(self.models_dir, exist_ok=True)
    
    def age_to_group(self, age):
        """Convert age to age group"""
        for group_name, (min_age, max_age) in self.age_groups.items():
            if min_age <= age <= max_age:
                return self.group_mapping[group_name]
        return self.group_mapping['Senior']  # Default to senior for very old ages
    
    def download_utkface_dataset(self):
        """Download and prepare UTKFace dataset"""
        print("Downloading UTKFace dataset...")
        try:
            # Using Hugging Face datasets to get UTKFace
            dataset = load_dataset("utkface")
            
            # Process the dataset
            processed_data = []
            
            for split in ['train', 'test']:
                if split in dataset:
                    for item in dataset[split]:
                        # Extract age from the dataset
                        age = item['age']
                        image = item['image']
                        
                        # Convert to age group
                        age_group = self.age_to_group(age)
                        
                        # Save image
                        img_array = np.array(image)
                        if len(img_array.shape) == 3:
                            # Ensure RGB format
                            if img_array.shape[2] == 4:  # RGBA
                                img_array = img_array[:, :, :3]
                            
                            # Save processed image
                            group_name = list(self.age_groups.keys())[age_group]
                            group_dir = os.path.join(self.data_dir, 'processed', group_name)
                            os.makedirs(group_dir, exist_ok=True)
                            
                            filename = f"{split}_{len(processed_data)}.jpg"
                            filepath = os.path.join(group_dir, filename)
                            
                            # Convert BGR to RGB for saving
                            img_rgb = cv2.cvtColor(img_array, cv2.COLOR_RGB2BGR)
                            cv2.imwrite(filepath, img_rgb)
                            
                            processed_data.append({
                                'filepath': filepath,
                                'age': age,
                                'age_group': age_group,
                                'group_name': group_name
                            })
            
            print(f"Processed {len(processed_data)} images")
            return processed_data
            
        except Exception as e:
            print(f"Error downloading dataset: {e}")
            print("Please download UTKFace dataset manually and place in data/utkface/")
            return None
    
    def create_data_generators(self, data_dir=None):
        """Create data generators for training"""
        if data_dir is None:
            data_dir = os.path.join(self.data_dir, 'processed')
        
        if not os.path.exists(data_dir):
            print(f"Data directory {data_dir} not found. Please run download_utkface_dataset() first.")
            return None, None, None
        
        # Data augmentation for training
        train_datagen = ImageDataGenerator(
            preprocessing_function=preprocess_input,
            rotation_range=20,
            width_shift_range=0.2,
            height_shift_range=0.2,
            horizontal_flip=True,
            zoom_range=0.2,
            validation_split=0.2
        )
        
        # Only preprocessing for validation
        val_datagen = ImageDataGenerator(
            preprocessing_function=preprocess_input,
            validation_split=0.2
        )
        
        # Create generators
        train_generator = train_datagen.flow_from_directory(
            data_dir,
            target_size=(224, 224),
            batch_size=32,
            class_mode='categorical',
            subset='training',
            shuffle=True
        )
        
        validation_generator = val_datagen.flow_from_directory(
            data_dir,
            target_size=(224, 224),
            batch_size=32,
            class_mode='categorical',
            subset='validation',
            shuffle=False
        )
        
        return train_generator, validation_generator, train_generator.class_indices
    
    def create_model(self, num_classes=5):
        """Create the age group classification model"""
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
        
        self.model = model
        return model
    
    def train_model(self, epochs=50, fine_tune_epochs=20):
        """Train the age group classification model"""
        # Create data generators
        train_gen, val_gen, class_indices = self.create_data_generators()
        
        if train_gen is None:
            return None
        
        # Create model
        model = self.create_model(num_classes=len(class_indices))
        
        # Callbacks
        callbacks = [
            ModelCheckpoint(
                os.path.join(self.models_dir, 'age_classifier_best.h5'),
                monitor='val_accuracy',
                save_best_only=True,
                mode='max',
                verbose=1
            ),
            EarlyStopping(
                monitor='val_accuracy',
                patience=10,
                mode='max',
                verbose=1,
                restore_best_weights=True
            ),
            ReduceLROnPlateau(
                monitor='val_loss',
                factor=0.2,
                patience=5,
                min_lr=1e-7,
                verbose=1
            )
        ]
        
        print("Training initial model...")
        # Initial training with frozen base
        history = model.fit(
            train_gen,
            validation_data=val_gen,
            epochs=epochs,
            callbacks=callbacks,
            verbose=1
        )
        
        # Fine-tuning: unfreeze some layers
        print("Fine-tuning model...")
        base_model = model.layers[0]
        base_model.trainable = True
        
        # Unfreeze the last 50 layers
        for layer in base_model.layers[:-50]:
            layer.trainable = False
        
        # Recompile with lower learning rate
        model.compile(
            optimizer=Adam(learning_rate=0.0001),
            loss='categorical_crossentropy',
            metrics=['accuracy']
        )
        
        # Continue training
        fine_tune_history = model.fit(
            train_gen,
            validation_data=val_gen,
            epochs=fine_tune_epochs,
            callbacks=callbacks,
            verbose=1
        )
        
        # Save the final model
        model.save(os.path.join(self.models_dir, 'age_classifier.h5'))
        
        # Save class indices
        import json
        with open(os.path.join(self.models_dir, 'class_indices.json'), 'w') as f:
            json.dump(class_indices, f)
        
        # Plot training history
        self.plot_training_history(history, fine_tune_history)
        
        # Evaluate model
        self.evaluate_model(model, val_gen, class_indices)
        
        return model
    
    def plot_training_history(self, history, fine_tune_history=None):
        """Plot training history"""
        plt.figure(figsize=(15, 5))
        
        # Accuracy plot
        plt.subplot(1, 3, 1)
        plt.plot(history.history['accuracy'], label='Training Accuracy')
        plt.plot(history.history['val_accuracy'], label='Validation Accuracy')
        if fine_tune_history:
            plt.plot(fine_tune_history.history['accuracy'], label='Fine-tune Training Acc')
            plt.plot(fine_tune_history.history['val_accuracy'], label='Fine-tune Validation Acc')
        plt.title('Model Accuracy')
        plt.xlabel('Epoch')
        plt.ylabel('Accuracy')
        plt.legend()
        
        # Loss plot
        plt.subplot(1, 3, 2)
        plt.plot(history.history['loss'], label='Training Loss')
        plt.plot(history.history['val_loss'], label='Validation Loss')
        if fine_tune_history:
            plt.plot(fine_tune_history.history['loss'], label='Fine-tune Training Loss')
            plt.plot(fine_tune_history.history['val_loss'], label='Fine-tune Validation Loss')
        plt.title('Model Loss')
        plt.xlabel('Epoch')
        plt.ylabel('Loss')
        plt.legend()
        
        # Combined plot
        plt.subplot(1, 3, 3)
        plt.plot(history.history['val_accuracy'], label='Initial Training')
        if fine_tune_history:
            plt.plot(fine_tune_history.history['val_accuracy'], label='Fine-tuning')
        plt.title('Validation Accuracy Comparison')
        plt.xlabel('Epoch')
        plt.ylabel('Validation Accuracy')
        plt.legend()
        
        plt.tight_layout()
        plt.savefig(os.path.join(self.models_dir, 'training_history.png'))
        plt.show()
    
    def evaluate_model(self, model, val_gen, class_indices):
        """Evaluate model and create confusion matrix"""
        # Get predictions
        y_pred = model.predict(val_gen)
        y_pred_classes = np.argmax(y_pred, axis=1)
        y_true = val_gen.classes
        
        # Classification report
        class_names = list(class_indices.keys())
        report = classification_report(y_true, y_pred_classes, target_names=class_names)
        print("Classification Report:")
        print(report)
        
        # Save classification report
        with open(os.path.join(self.models_dir, 'classification_report.txt'), 'w') as f:
            f.write(report)
        
        # Confusion matrix
        cm = confusion_matrix(y_true, y_pred_classes)
        plt.figure(figsize=(10, 8))
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
                   xticklabels=class_names, yticklabels=class_names)
        plt.title('Confusion Matrix')
        plt.xlabel('Predicted')
        plt.ylabel('Actual')
        plt.savefig(os.path.join(self.models_dir, 'confusion_matrix.png'))
        plt.show()
        
        return report, cm

def main():
    trainer = AgeGroupTrainer()
    
    print("Age Group Recognition Model Training")
    print("=" * 50)
    
    # Download dataset (optional - you can skip if you have data)
    # data = trainer.download_utkface_dataset()
    
    # Train model
    print("\nStarting model training...")
    model = trainer.train_model(epochs=30, fine_tune_epochs=15)
    
    if model:
        print("\nTraining completed successfully!")
        print(f"Model saved to: {trainer.models_dir}/age_classifier.h5")
    else:
        print("\nTraining failed. Please check the data directory.")

if __name__ == "__main__":
    main()
