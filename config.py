import os
import cv2

class Config:
    """Configuration settings for the Age Group Recognition System"""
    
    # Flask Configuration
    SECRET_KEY = os.environ.get('SECRET_KEY') or 'dev-secret-key-change-in-production'
    DEBUG = os.environ.get('FLASK_DEBUG', 'True').lower() == 'true'
    
    # Upload Configuration
    MAX_CONTENT_LENGTH = 16 * 1024 * 1024  # 16MB max file size
    UPLOAD_FOLDER = 'uploads'
    ALLOWED_EXTENSIONS = {'png', 'jpg', 'jpeg', 'gif'}
    
    # Model Configuration
    MODEL_PATH = 'models/age_classifier.h5'
    CLASS_INDICES_PATH = 'models/class_indices.json'
    FACE_CASCADE_PATH = cv2.data.haarcascades + 'haarcascade_frontalface_default.xml'
    
    # Image Processing
    IMAGE_SIZE = (224, 224)
    CONFIDENCE_THRESHOLD = 0.3  # Minimum confidence to show results
    
    # Age Groups Configuration
    AGE_GROUPS = {
        0: {"name": "Child", "range": "0-12", "color": "#4CAF50"},
        1: {"name": "Teen", "range": "13-19", "color": "#2196F3"},
        2: {"name": "Young Adult", "range": "20-39", "color": "#FF9800"},
        3: {"name": "Adult", "range": "40-59", "color": "#9C27B0"},
        4: {"name": "Senior", "range": "60+", "color": "#F44336"}
    }
    
    # Training Configuration
    BATCH_SIZE = 32
    EPOCHS = 50
    FINE_TUNE_EPOCHS = 20
    LEARNING_RATE = 0.001
    FINE_TUNE_LEARNING_RATE = 0.0001
    
    # Data Augmentation
    ROTATION_RANGE = 20
    WIDTH_SHIFT_RANGE = 0.2
    HEIGHT_SHIFT_RANGE = 0.2
    HORIZONTAL_FLIP = True
    ZOOM_RANGE = 0.2
    
    # Privacy and Ethics
    PRIVACY_NOTICE = """
    This system processes images locally for age group classification.
    Images are not stored permanently and are used only for immediate analysis.
    No personal identification is performed.
    """
    
    @staticmethod
    def init_app(app):
        """Initialize Flask application with configuration"""
        # Create necessary directories
        os.makedirs(app.config['UPLOAD_FOLDER'], exist_ok=True)
        os.makedirs('models', exist_ok=True)
        os.makedirs('data', exist_ok=True)
        os.makedirs('logs', exist_ok=True)
