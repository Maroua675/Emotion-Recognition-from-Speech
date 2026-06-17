# Emotion-Recognition-from-Speech
# Speech Emotion Recognition using CNN, RNN, and LSTM

## Overview

This project implements a Speech Emotion Recognition (SER) system using Deep Learning. The objective is to classify human emotions from speech recordings by extracting Mel-Frequency Cepstral Coefficients (MFCCs) from audio signals and training different neural network architectures.

The project uses the RAVDESS (Ryerson Audio-Visual Database of Emotional Speech and Song) dataset and compares the performance of three popular deep learning models:

* 2D Convolutional Neural Network (CNN)
* Simple Recurrent Neural Network (RNN)
* Long Short-Term Memory Network (LSTM)

## Features

* Audio preprocessing and MFCC feature extraction using Librosa.
* Automatic padding and truncation of audio features to ensure consistent input dimensions.
* Label encoding for emotion classification.
* Train-test data splitting with stratification.
* Comparative evaluation of CNN, RNN, and LSTM architectures.
* Accuracy visualization using Matplotlib.

## Dataset

The project is designed for the RAVDESS emotional speech dataset, which contains recordings labeled with eight emotions:

* Neutral
* Calm
* Happy
* Sad
* Angry
* Fearful
* Disgust
* Surprised

A mock-data mode is also provided for testing the complete pipeline without downloading the dataset.

## Technologies Used

* Python
* TensorFlow / Keras
* Librosa
* NumPy
* Scikit-learn
* Matplotlib

## Methodology

1. Load audio files from the dataset.
2. Extract 40 MFCC coefficients from each recording.
3. Pad or truncate features to a fixed shape of 40 × 108.
4. Encode emotion labels into numerical classes.
5. Split data into training and testing sets.
6. Train CNN, RNN, and LSTM models.
7. Evaluate model performance using classification accuracy.
8. Compare results and identify the best-performing architecture.

## Model Architectures

### CNN

Treats MFCC features as grayscale images and learns spatial patterns using convolutional layers.

### Simple RNN

Processes MFCC frames sequentially to capture temporal dependencies in speech.

### LSTM

An advanced recurrent architecture capable of learning long-term temporal relationships and handling sequence information more effectively than standard RNNs.

## Results

The project automatically evaluates all models on the test set and generates a performance comparison chart. The model with the highest test accuracy is reported as the best-performing architecture.

## Future Improvements

* Data augmentation for speech signals.
* Hyperparameter tuning.
* Bidirectional LSTM and GRU architectures.
* Attention mechanisms.
* Transformer-based speech emotion recognition models.
* Cross-validation and additional evaluation metrics (F1-score, Precision, Recall).

## Author

Developed as a Deep Learning project for Speech Emotion Recognition using audio signal processing and neural networks.

