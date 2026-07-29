"""
Configuration settings for the SonicSense AI Music Intelligence Platform.
Centralizes all paths, hyperparameters, and audio feature extraction parameters.
"""

import os
from pathlib import Path

# ==============================================================================
# 1. Directory Structure and Paths
# ==============================================================================
SRC_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = SRC_DIR.parent

DATASET_DIR = PROJECT_ROOT / "dataset"
MODELS_DIR = PROJECT_ROOT / "models"
NOTEBOOKS_DIR = PROJECT_ROOT / "notebooks"
OUTPUT_DIR = PROJECT_ROOT / "output"
IMAGES_DIR = PROJECT_ROOT / "images"
SAMPLE_AUDIO_DIR = PROJECT_ROOT / "sample_audio"

# Ensure all directories exist
for directory in [DATASET_DIR, MODELS_DIR, NOTEBOOKS_DIR, OUTPUT_DIR, IMAGES_DIR, SAMPLE_AUDIO_DIR]:
    directory.mkdir(parents=True, exist_ok=True)

# Saved Artifacts
MODEL_PATH = MODELS_DIR / "sonicsense_cnn.keras"
SCALER_PATH = MODELS_DIR / "feature_scaler.joblib"
LABEL_ENCODER_PATH = MODELS_DIR / "label_encoder.joblib"
GENRE_STATS_PATH = MODELS_DIR / "genre_statistics.joblib"

# ==============================================================================
# 2. Audio Processing Parameters
# ==============================================================================
SAMPLE_RATE = 22050  # Standard librosa sampling rate
DURATION = 10        # Standard duration in seconds for feature extraction / chunking
MONO = True

# Feature Extraction Settings
N_FFT = 2048
HOP_LENGTH = 512
N_MELS = 128
N_MFCC = 20

# Expected shape for 2D CNN (Mel Spectrogram matrix)
# Time steps = (SAMPLE_RATE * DURATION) / HOP_LENGTH
# 220500 / 512 = 430.66 -> Rounded to 431
INPUT_SHAPE = (N_MELS, 431, 1)

# ==============================================================================
# 3. Model Training Hyperparameters
# ==============================================================================
BATCH_SIZE = 32
EPOCHS = 30
LEARNING_RATE = 0.001
VAL_SPLIT = 0.2
EARLY_STOPPING_PATIENCE = 5

# ==============================================================================
# 4. Genre Definitions
# ==============================================================================
GENRES = [
    "blues",
    "classical",
    "country",
    "disco",
    "hiphop",
    "jazz",
    "metal",
    "pop",
    "reggae",
    "rock"
]

# ==============================================================================
# 5. Explainable AI and Recommendations Settings
# ==============================================================================
# Similarity distance metric ('cosine' or 'euclidean')
RECOMMENDER_METRIC = "cosine"
RECOMMENDER_TOP_K = 5
