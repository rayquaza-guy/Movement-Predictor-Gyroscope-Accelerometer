# Human Activity Recognition — Movement Predictor

A deep learning project that uses **accelerometer and gyroscope data to recognize human movement and physical activities**.

Built around a CNN-LSTM architecture, the project explores how temporal motion signals collected through wearable sensors can be used to classify human activities. It also explores model optimization and deployment through TensorFlow Lite, making the system more suitable for resource-constrained edge devices.

## Overview

Gesture-based human-machine interaction is becoming increasingly relevant in applications such as wearable technology, healthcare monitoring, fitness tracking and industrial automation.

This project addresses a similar problem: identifying human activities from inertial sensor measurements.

Using the UCI Human Activity Recognition (HAR) dataset, the system processes accelerometer and gyroscope signals to classify six different activities.

The project also compares a basic Dense Neural Network against a CNN-LSTM model and investigates whether quantization can reduce model size without sacrificing prediction accuracy.

## Activities Recognized

The model classifies six activities:

| Activity | Description |
|---|---|
| Walking | Normal walking movement |
| Upstairs | Walking upstairs |
| Downstairs | Walking downstairs |
| Sitting | Seated and stationary |
| Standing | Upright and stationary |
| Laying | Lying down |

## Dataset

The project uses the **UCI Human Activity Recognition Using Smartphones Dataset**.

The dataset contains inertial sensor recordings collected from smartphones worn by participants while performing different physical activities.

### Sensor Inputs

Nine time-series channels are used as model inputs:

**Body Acceleration**
- body_acc_x
- body_acc_y
- body_acc_z

**Body Gyroscope**
- body_gyro_x
- body_gyro_y
- body_gyro_z

**Total Acceleration**
- total_acc_x
- total_acc_y
- total_acc_z

Each sample contains 128 consecutive time steps across all nine channels, resulting in an input shape of:

```text
(128, 9)
```

### Data Preprocessing

The preprocessing pipeline includes:

1. Loading the training and testing datasets.
2. Combining the nine sensor channels into a single three-dimensional input array.
3. Converting activity labels into zero-indexed classes.
4. Splitting the training dataset into training and validation sets using an 80:20 split.
5. Applying channel-wise standardization using training-set statistics.
6. Applying the same normalization parameters to validation and testing data.

The original test set is retained for final model evaluation.

## Models Implemented

Two neural network architectures are implemented and compared.

### 1. Dense Neural Network (Baseline)

A basic neural network used as a baseline for activity classification.

Architecture:

```text
Input (128 × 9)
      |
    Flatten
      |
 Dense (64, ReLU)
      |
 Dense (6, Softmax)
      |
 Activity Prediction
```

The model is trained for 15 epochs using the Adam optimizer and sparse categorical cross-entropy loss.

### 2. CNN-LSTM (Primary Model)

The primary model combines Convolutional Neural Networks (CNNs) and Long Short-Term Memory (LSTM) networks.

The CNN layers extract local patterns from the sensor signals, while the LSTM layer captures temporal dependencies across the movement sequence.

Architecture:

```text
Input (128 × 9)
      |
 Conv1D (32 filters, kernel size 5)
      |
 MaxPooling1D
      |
 Conv1D (64 filters, kernel size 5)
      |
 MaxPooling1D
      |
 LSTM (64 units)
      |
 Dropout (0.3)
      |
 Dense (6, Softmax)
      |
 Activity Prediction
```

Training configuration:
- Optimizer: Adam
- Loss function: Sparse Categorical Cross-Entropy
- Epochs: 20
- Batch size: 64
- Evaluation: Test accuracy and confusion matrix

## Results & Model Comparison

The models are evaluated using classification accuracy and confusion matrices.

### Performance Comparison

| Model | Test Accuracy | Model Size |
|---|---:|---:|
| Dense Neural Network | 89.2% | 290 KB |
| CNN-LSTM | 91.8% | 187.4 KB |
| Quantized CNN-LSTM | 91.8% | 64.5 KB |

*Values reported in the project's evaluation plots.*

### Key Observations

- The CNN-LSTM achieves a higher classification accuracy than the Dense baseline.
- Combining convolutional and recurrent layers helps capture temporal patterns in movement signals.
- The quantized model achieves the same reported accuracy as the full-precision model.
- Quantization reduces the CNN-LSTM model size from 187.4 KB to 64.5 KB, approximately a 65.6% reduction.

### Confusion Matrices

The confusion matrices provide a class-wise breakdown of correct predictions and misclassifications.

![Confusion Matrices](confusion_matrices.png)

### Model Comparison Visualization

![Model Comparison](model_comparison.png)

## Edge AI & TensorFlow Lite

An important part of this project is exploring the transition from model training to edge deployment.

The trained CNN-LSTM model is converted into two TensorFlow Lite formats:

**1. Float32 Model**

- Retains the original 32-bit floating-point weights.
- Provides a lightweight inference format compared to the original Keras model.

**2. Quantized Model**

- Uses TensorFlow Lite post-training optimization.
- Reduces model weight precision to improve storage efficiency.
- Produces a significantly smaller model suitable for resource-constrained environments.

Both converted models are evaluated against the original test dataset to compare their classification accuracy.

Generated model files:

```text
cnn_lstm.keras
model_float.tflite
model_quant.tflite
```

## Tech Stack

| Technology | Purpose |
|---|---|
| Python | Core programming language |
| NumPy | Numerical operations and array processing |
| Pandas | Dataset loading and manipulation |
| Scikit-learn | Dataset splitting and evaluation |
| TensorFlow / Keras | Deep learning model development and training |
| CNN | Spatial and local signal feature extraction |
| LSTM | Temporal sequence learning |
| TensorFlow Lite | Lightweight model conversion |
| Matplotlib / Seaborn | Data visualization |

## Project Structure

```text
Movement-Predictor-Gyroscope-Accelerometer/
│
├── data/
│   └── UCI HAR Dataset/
│
├── check_data.py
├── har_data.py
├── train_dense.py
├── train_cnn_lstm.py
├── convert_tflite.py
├── make_plots.py
│
├── cnn_lstm.keras
├── model_float.tflite
├── model_quant.tflite
│
├── activity_signals.png
├── confusion_matrices.png
├── model_comparison.png
│
└── README.md
```
