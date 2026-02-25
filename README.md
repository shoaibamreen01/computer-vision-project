# Facial Emotion Recognition using CNN

A deep learning project that recognizes and classifies facial emotions from images using a Convolutional Neural Network (CNN). The model can detect seven different emotions: Angry, Disgust, Fear, Happy, Sad, Surprise, and Neutral.

## 📋 Table of Contents

- [Project Overview](#project-overview)
- [Features](#features)
- [Dataset](#dataset)
- [Requirements](#requirements)
- [Installation](#installation)
- [Model Architecture](#model-architecture)
- [Usage](#usage)
- [Results](#results)
- [File Structure](#file-structure)

## 🎯 Project Overview

This project implements a facial emotion recognition system using TensorFlow/Keras. The model is trained on the FER (Facial Expression Recognition) Stable Diffusion dataset and can analyze emotions in static images or real-time camera input. It includes comprehensive evaluation metrics including confusion matrix, classification reports, and accuracy/loss visualizations.

## ✨ Features

- **Emotion Classification**: Recognizes 7 different emotions from facial images
- **Real-time Image Capture**: Capture photos directly from webcam and analyze emotions
- **Model Training**: Full CNN training pipeline with data augmentation
- **Evaluation Metrics**: 
  - Confusion Matrix
  - Classification Report (Precision, Recall, F1-Score)
  - Training/Validation Accuracy and Loss plots
- **Visualization**: Emotion probability bar charts and model performance graphs
- **Pre-trained Model**: Saves and loads trained models for inference

## 📊 Dataset

- **Source**: [FER Stable Diffusion Dataset](https://www.kaggle.com/datasets/mejiaescobarchris/fer-stable-diffusion-dataset)
- **Resolution**: 48×48 grayscale images
- **Classes**: 7 emotion categories (Angry, Disgust, Fear, Happy, Sad, Surprise, Neutral)
- **Train/Test Split**: Separate training and test directories

### Download Dataset

```bash
kaggle datasets download -d mejiaescobarchris/fer-stable-diffusion-dataset
```

## 📦 Requirements

- Python 3.7+
- NumPy
- OpenCV (cv2)
- TensorFlow 2.x with Keras
- scikit-learn
- Matplotlib
- Seaborn
- Kaggle CLI

## 🔧 Installation

1. Install required packages:
```bash
pip install numpy opencv-python tensorflow scikit-learn matplotlib seaborn kaggle
```

2. Configure Kaggle API credentials:
   - Download API token from Kaggle account settings
   - Place `kaggle.json` in `~/.kaggle/` directory

## 🧠 Model Architecture

The CNN model consists of:

- **Convolutional Layers**: 
  - Conv2D (32 filters, 3×3 kernel) → Conv2D (64 filters, 3×3 kernel)
  - Conv2D (128 filters, 3×3 kernel) × 2

- **Pooling Layers**: MaxPooling2D (2×2) after each Conv2D layer

- **Regularization**: Dropout (0.25 and 0.5) to prevent overfitting

- **Dense Layers**:
  - Flatten → Dense (1024 units with ReLU) → Dropout (0.5)
  - Output Dense (7 units with Softmax) for 7 emotion classes

- **Optimizer**: Adam with learning rate 0.0001 and decay 1e-6
- **Loss Function**: Categorical Crossentropy

## 🚀 Usage

### Training the Model

The notebook walks through the complete training pipeline:

1. **Download and extract dataset**
2. **Load and preprocess images** with ImageDataGenerator
3. **Build and compile the CNN model**
4. **Train** for 30 epochs with batch size of 64
5. **Save the trained model** as `model.h5`

### Inference on Images

```python
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing import image
import numpy as np

# Load the trained model
emotion_model = load_model('model.h5')

# Load and preprocess image
img = image.load_img('photo.jpg', color_mode="grayscale", target_size=(48, 48))
x = image.img_to_array(img)
x = np.expand_dims(x, axis=0)
x /= 255

# Predict emotions
predictions = emotion_model.predict(x)
```

### Real-time Analysis

The notebook includes functionality to:
- Capture photos from user webcam
- Crop faces using Haar Cascade classifier
- Analyze emotions in the captured image
- Display probability distribution

## 📈 Results

The model provides comprehensive evaluation including:

- **Confusion Matrix**: Visual representation of prediction accuracy per emotion class
- **Classification Report**: Precision, Recall, and F1-Score for each emotion
- **Test Accuracy & Loss**: Overall model performance metrics
- **Training History Plots**: Accuracy and loss trends over epochs

## 📁 File Structure

```
Computer_vision-/
├── Project_image_shoaib.ipynb    # Main Jupyter notebook with full pipeline
├── model.h5                       # Trained emotion recognition model
├── README.md                      # Project documentation
└── .git/                          # Git repository
```

## 🎓 Model Emotions

The model can classify the following 7 emotions:
1. **Angry** - Expression of anger
2. **Disgust** - Expression of disgust
3. **Fear** - Expression of fear
4. **Happy** - Expression of happiness
5. **Sad** - Expression of sadness
6. **Surprise** - Expression of surprise
7. **Neutral** - Neutral face expression

## 🔍 Face Detection

The project uses **Haar Cascade Classifier** for face detection before emotion classification:
- Detects faces in images
- Crops detected faces
- Resizes to 48×48 for model input

## 💡 Key Techniques

- **Data Augmentation**: Image scaling (1/255 normalization)
- **Batch Processing**: 64 samples per batch
- **Early Stopping Capability**: Monitor validation metrics
- **Image Prediction**: Batch prediction mode compatible

## 📝 Notes

- The model works best with frontal face images
- Images should be well-lit for better accuracy
- Grayscale conversion is applied for uniformity
- The model expects 48×48 pixel input dimensions

## 👨‍💻 Author

Created by Shoaib

---

For questions or improvements, feel free to contribute or open an issue!
