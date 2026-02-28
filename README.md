# Age Group Recognition System

A web-based automatic age group recognition system using computer vision and deep learning techniques. This system classifies faces into age groups rather than predicting exact ages, making it suitable for academic research and educational purposes.

**Final Year Undergraduate Project by OKOYE CHIOMA BLESSING (FUO/21/CSI/16692)**  
Department: Computer Science and Informatics

## 🎯 Project Overview

### Problem Statement
The system recognizes age groups from facial images using deep learning, providing predictions for five distinct categories:
- **Child** (0-12 years)
- **Teen** (13-19 years)  
- **Young Adult** (20-39 years)
- **Adult** (40-59 years)
- **Senior** (60+ years)

### Target Users
- Researchers in computer vision and machine learning
- Students studying deep learning and image processing
- Academic organizations for educational purposes
- Developers learning about transfer learning applications

## 🏗️ System Architecture

```
┌─────────────────┐    ┌─────────────────┐    ┌─────────────────┐
│   Frontend      │    │   Flask Backend │    │   ML Model      │
│                 │    │                 │    │                 │
│ • Webcam        │◄──►│ • Image         │◄──►│ • MobileNetV2   │
│ • Upload        │    │   Processing    │    │ • Face Detection│
│ • Results       │    │ • API Endpoints │    │ • Classification│
│ • Student Info  │    │ • CORS Support  │    │ • Custom Layers │
└─────────────────┘    └─────────────────┘    └─────────────────┘
```

### Technology Stack

#### Backend
- **Python 3.8+** - Primary programming language
- **Flask 2.3.3** - Web framework for API endpoints
- **Flask-CORS 4.0.0** - Cross-origin resource sharing
- **TensorFlow 2.13.0** - Deep learning framework
- **OpenCV 4.8.1.78** - Computer vision and face detection
- **NumPy 1.24.3** - Numerical operations
- **Pandas 2.0.3** - Data handling

#### Frontend
- **HTML5** - Page structure with semantic markup
- **CSS3** - Custom styling with responsive design
- **JavaScript** - Webcam interaction and API communication
- **Bootstrap 5.1.3** - Responsive UI framework
- **Font Awesome 6.0** - Icon library
- **Custom CSS** - Professional styling with animations

#### Machine Learning
- **MobileNetV2** - Pre-trained CNN for transfer learning
- **Transfer Learning** - Faster training with better accuracy
- **Face Detection** - Haar Cascade classifiers
- **Data Augmentation** - Improved model generalization

## 📊 Datasets

### Primary Dataset
- **Synthetic Training Data** - Custom-generated age-specific features
- **Targeted Approach** - Distinctive characteristics for each age group
- **60 images per age group** - Total 300 training images
- **Age-specific features** - Wrinkles, acne, face shape, etc.

### Dataset Properties
- **Age Group Mapping**: Child, Teen, Young Adult, Adult, Senior
- **Image Size**: 224x224 RGB
- **Data Augmentation**: Rotation, zoom, brightness, flip
- **Validation Split**: 15-20% for model validation

## 🚀 Installation & Setup

### Prerequisites
- Python 3.8 or higher
- 8GB RAM minimum (4GB can work but slower)
- Webcam (built-in or external)
- Stable internet connection

### Installation Steps

1. **Clone the repository**
```bash
git clone <repository-url>
cd age-group-recognition
```

2. **Create virtual environment**
```bash
python -m venv venv
# Windows
venv\Scripts\activate
# macOS/Linux
source venv/bin/activate
```

3. **Install dependencies**
```bash
pip install -r requirements.txt
```

4. **Train the model**
```bash
python targeted_train.py
```

5. **Run the application**
```bash
python app.py
```

6. **Access the application**
Open your web browser and go to `http://localhost:5000`

## 🎮 Usage Guide

### Webcam Capture
1. Click on "Webcam Capture" tab
2. Click "Start Webcam" to activate camera
3. Position your face in the frame
4. Click "Capture Photo" to take a picture
5. View the age group prediction results

### Image Upload
1. Click on "Upload Image" tab
2. Drag and drop an image or click to browse
3. Select a JPEG or PNG image file
4. Click "Analyze Image" to process
5. View the age group prediction results

### Understanding Results
- **Age Group** - Predicted category (Child, Teen, etc.)
- **Confidence** - Model's confidence level (0-100%)
- **Visual Feedback** - Confidence bar and analyzed image

## 🧠 Model Details

### Architecture
- **Base Model**: MobileNetV2 (pre-trained on ImageNet)
- **Custom Layers**: Global Average Pooling, Dense layers with Dropout
- **Output Layer**: 5 neurons with softmax activation
- **Input Shape**: 224x224x3 RGB images

### Training Process
1. **Targeted Data Generation**: Create age-specific synthetic faces
2. **Transfer Learning**: Freeze base model, train custom layers
3. **Fine-tuning**: Enhanced architecture with more layers
4. **Data Augmentation**: Apply transformations to prevent overfitting
5. **Validation**: 15-20% data split for validation during training

### Performance Metrics
- **Accuracy**: Overall classification accuracy
- **Precision**: True positive rate for each class
- **Recall**: Sensitivity for each age group
- **F1-Score**: Harmonic mean of precision and recall
- **Confusion Matrix**: Detailed classification analysis

## 📁 Project Structure

```
age-group-recognition/
├── app.py                 # Main Flask application
├── targeted_train.py      # Enhanced model training script
├── debug_predictions.py   # Model debugging utilities
├── check_dependencies.py  # Dependency verification
├── requirements.txt       # Python dependencies
├── README.md             # Project documentation
├── config.py             # Configuration settings
├── models/               # Trained model files
│   ├── age_classifier.h5
│   └── class_indices.json
├── data/                 # Training data
│   ├── targeted/         # Synthetic training data
│   └── processed/        # Processed datasets
├── templates/            # HTML templates
│   └── index.html        # Main web interface
├── static/               # Static files
│   ├── css/
│   │   └── style.css     # Custom stylesheet
│   ├── js/
│   │   └── app.js        # Frontend JavaScript
│   └── images/
│       └── logo.png      # Application logo
└── docs/                 # Additional documentation
    ├── training_history.png
    ├── confusion_matrix.png
    └── classification_report.txt
```

## 🔧 API Endpoints

### POST `/predict`
Predict age group from base64 image data.

**Request:**
```json
{
  "image": "data:image/jpeg;base64,/9j/4AAQSkZJRgABAQ..."
}
```

**Response:**
```json
{
  "age_group": "Young Adult (20-39)",
  "confidence": 0.85,
  "class_id": 2
}
```

### POST `/upload`
Upload image file for age group prediction.

**Request:** Multipart form data with file field.

**Response:** Same as `/predict` endpoint.

### GET `/health`
Health check endpoint.

**Response:**
```json
{
  "status": "healthy",
  "model_loaded": true
}
```

## 🛡️ Ethical & Privacy Considerations

### Privacy Protection
- **No Permanent Storage**: Images are processed temporarily and not stored
- **Local Processing**: All computations happen on the local server
- **No Personal Identification**: System only predicts age groups, not identities
- **User Consent**: Explicit user consent required for image processing

### Ethical Usage
- **Academic Purpose**: Designed for research and education only
- **Bias Awareness**: Model trained on diverse synthetic data
- **Fair Use**: Not intended for commercial or surveillance applications
- **Transparency**: Clear communication about system limitations

### Limitations
- **Lighting Conditions**: Performance varies with lighting
- **Face Angles**: Best results with frontal face views
- **Synthetic Training**: Model trained on generated data
- **Age Range**: Accuracy may vary for extreme age groups

## 🧪 Testing & Evaluation

### Model Evaluation
```bash
# Run evaluation on test data
python debug_predictions.py
```

### System Testing
1. **Unit Tests**: Test individual components
2. **Integration Tests**: Test API endpoints
3. **User Testing**: Test complete workflow
4. **Performance Testing**: Test response times

### Dependency Verification
```bash
# Check all dependencies are installed
python check_dependencies.py
```

## 📈 Performance Optimization

### Hardware Requirements
- **Minimum**: 8GB RAM, dual-core CPU
- **Recommended**: 16GB RAM, quad-core CPU, GPU
- **GPU Support**: CUDA-compatible GPU for faster training

### Optimization Techniques
- **Model Quantization**: Reduce model size for faster inference
- **Batch Processing**: Process multiple images simultaneously
- **Caching**: Cache frequent predictions
- **Load Balancing**: Distribute requests across multiple instances

## 🚀 Deployment Options

### Local Deployment
```bash
python app.py
```

### Docker Deployment
```dockerfile
FROM python:3.9-slim
WORKDIR /app
COPY requirements.txt .
RUN pip install -r requirements.txt
COPY . .
EXPOSE 5000
CMD ["python", "app.py"]
```

### Cloud Deployment
- **Heroku**: Easy deployment with free tier
- **AWS EC2**: Scalable cloud deployment
- **Google Cloud**: AI Platform integration
- **Azure**: App Service deployment

## 🎨 UI/UX Features

### Design Highlights
- **Responsive Layout**: Works on desktop and mobile devices
- **Side-by-Side Layout**: Project info (1/3) + Input controls (2/3)
- **Professional Styling**: Modern gradients and animations
- **Student Information**: Academic project details prominently displayed
- **Interactive Elements**: Hover effects, smooth transitions

### Accessibility
- **Semantic HTML**: Proper heading hierarchy
- **Keyboard Navigation**: All interactive elements accessible
- **Screen Reader Support**: Alt text and ARIA labels
- **Color Contrast**: WCAG compliant color schemes

## 🤝 Contributing

### Development Workflow
1. Fork the repository
2. Create feature branch
3. Make changes with tests
4. Submit pull request

### Code Guidelines
- Follow PEP 8 Python style
- Add comments for complex logic
- Include docstrings for functions
- Write unit tests for new features

## 📚 References

### Academic Papers
1. "Age and Gender Classification using Convolutional Neural Networks"
2. "Deep Learning for Facial Age Estimation"
3. "Transfer Learning for Computer Vision Applications"

### Frameworks
- [TensorFlow Documentation](https://www.tensorflow.org/)
- [Flask Documentation](https://flask.palletsprojects.com/)
- [OpenCV Documentation](https://opencv.org/)

## 📄 License

This project is licensed under the MIT License - see the LICENSE file for details.

## 📞 Support

For questions and support:
- Create an issue on GitHub
- Check the documentation
- Review the FAQ section

---

**Note**: This system is designed for academic and research purposes only. Users must ensure compliance with applicable privacy laws and regulations when processing facial images.

**Project Status**: ✅ Complete - Ready for academic evaluation and demonstration

## 📁 Project Structure

```
age-group-recognition/
├── app.py                 # Main Flask application
├── train_model.py         # Model training script
├── requirements.txt       # Python dependencies
├── README.md             # Project documentation
├── models/               # Trained model files
│   ├── age_classifier.h5
│   └── class_indices.json
├── data/                 # Training data
│   └── processed/
├── templates/            # HTML templates
│   └── index.html
├── static/               # Static files
│   └── js/
│       └── app.js
└── docs/                 # Additional documentation
    ├── training_history.png
    ├── confusion_matrix.png
    └── classification_report.txt
```

## 🔧 API Endpoints

### POST `/predict`
Predict age group from base64 image data.

**Request:**
```json
{
  "image": "data:image/jpeg;base64,/9j/4AAQSkZJRgABAQ..."
}
```

**Response:**
```json
{
  "age_group": "Young Adult (20-39)",
  "confidence": 0.85,
  "class_id": 2
}
```

### POST `/upload`
Upload image file for age group prediction.

**Request:** Multipart form data with file field.

**Response:** Same as `/predict` endpoint.

### GET `/health`
Health check endpoint.

**Response:**
```json
{
  "status": "healthy",
  "model_loaded": true
}
```

## 🛡️ Ethical & Privacy Considerations

### Privacy Protection
- **No Permanent Storage**: Images are processed temporarily and not stored
- **Local Processing**: All computations happen on the local server
- **No Personal Identification**: System only predicts age groups, not identities
- **User Consent**: Explicit user consent required for image processing

### Ethical Usage
- **Academic Purpose**: Designed for research and education only
- **Bias Awareness**: Model may have biases based on training data
- **Fair Use**: Not intended for commercial or surveillance applications
- **Transparency**: Clear communication about system limitations

### Limitations
- **Lighting Conditions**: Performance varies with lighting
- **Face Angles**: Best results with frontal face views
- **Demographic Bias**: May perform differently across ethnicities
- **Age Range**: Accuracy may vary for extreme age groups

## 🧪 Testing & Evaluation

### Model Evaluation
```bash
# Run evaluation on test set
python -c "
from train_model import AgeGroupTrainer
trainer = AgeGroupTrainer()
# Load test data and evaluate
"
```

### System Testing
1. **Unit Tests**: Test individual components
2. **Integration Tests**: Test API endpoints
3. **User Testing**: Test complete workflow
4. **Performance Testing**: Test response times

## 📈 Performance Optimization

### Hardware Requirements
- **Minimum**: 8GB RAM, dual-core CPU
- **Recommended**: 16GB RAM, quad-core CPU, GPU
- **GPU Support**: CUDA-compatible GPU for faster training

### Optimization Techniques
- **Model Quantization**: Reduce model size for faster inference
- **Batch Processing**: Process multiple images simultaneously
- **Caching**: Cache frequent predictions
- **Load Balancing**: Distribute requests across multiple instances

## 🚀 Deployment Options

### Local Deployment
```bash
python app.py
```

### Docker Deployment
```dockerfile
FROM python:3.9-slim
WORKDIR /app
COPY requirements.txt .
RUN pip install -r requirements.txt
COPY . .
EXPOSE 5000
CMD ["python", "app.py"]
```

### Cloud Deployment
- **Heroku**: Easy deployment with free tier
- **AWS EC2**: Scalable cloud deployment
- **Google Cloud**: AI Platform integration
- **Azure**: App Service deployment

## 🤝 Contributing

### Development Workflow
1. Fork the repository
2. Create feature branch
3. Make changes with tests
4. Submit pull request

### Code Guidelines
- Follow PEP 8 Python style
- Add comments for complex logic
- Include docstrings for functions
- Write unit tests for new features

## 📚 References

### Academic Papers
1. "Age and Gender Classification using Convolutional Neural Networks"
2. "Deep Learning for Facial Age Estimation"
3. "Transfer Learning for Computer Vision Applications"

### Datasets
- [UTKFace Dataset](https://susanqq.github.io/UTKFace/)
- [Hugging Face Datasets](https://huggingface.co/datasets)
- [IMDB-WIKI Dataset](https://data.vision.ee.ethz.ch/cvl/rothe/imdb-wiki/)

### Frameworks
- [TensorFlow Documentation](https://www.tensorflow.org/)
- [Flask Documentation](https://flask.palletsprojects.com/)
- [OpenCV Documentation](https://opencv.org/)

## 📄 License

This project is licensed under the MIT License - see the LICENSE file for details.

## 📞 Support

For questions and support:
- Create an issue on GitHub
- Check the documentation
- Review the FAQ section

---

**Note**: This system is designed for academic and research purposes only. Users must ensure compliance with applicable privacy laws and regulations when processing facial images.
