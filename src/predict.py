"""
Inference module for SonicSense AI.
Provides prediction pipeline to load saved models, process files, 
and output predicted genres with confidence metrics.
"""

import sys
from pathlib import Path

# Ensure project root is in python path
sys.path.append(str(Path(__file__).resolve().parent.parent))

import os
import logging
import numpy as np
import joblib


# Suppress tensorflow warnings
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"
try:
    import tensorflow as tf
    HAS_TENSORFLOW = True
except ImportError:
    from src import tf_fallback as tf
    HAS_TENSORFLOW = False

from src import config
from src.preprocessing import preprocess_audio
from src.feature_extraction import extract_mel_spectrogram, extract_feature_summary

logger = logging.getLogger(__name__)

# Global cache for assets
_ASSETS = {}

def load_prediction_assets():
    """
    Loads and caches the model, scaler, label encoder, and genre stats.
    """
    global _ASSETS
    if _ASSETS:
        return _ASSETS
        
    if not config.MODEL_PATH.exists():
        raise FileNotFoundError(
            f"Trained model not found at {config.MODEL_PATH}. "
            "Please run 'python src/train.py' first."
        )
        
    try:
        logger.info("Loading SonicSense AI model assets...")
        # Force loading inside CPU mode if GPU is not required/configured
        if HAS_TENSORFLOW:
            model = tf.keras.models.load_model(str(config.MODEL_PATH))
        else:
            model = tf.load_model(str(config.MODEL_PATH))
        label_encoder = joblib.load(config.LABEL_ENCODER_PATH)
        scaler = joblib.load(config.SCALER_PATH)

        
        # Load optional statistics if present
        genre_stats = {}
        if config.GENRE_STATS_PATH.exists():
            genre_stats = joblib.load(config.GENRE_STATS_PATH)
            
        _ASSETS = {
            "model": model,
            "label_encoder": label_encoder,
            "scaler": scaler,
            "genre_stats": genre_stats
        }
        logger.info("Assets loaded successfully.")
        return _ASSETS
    except Exception as e:
        logger.error(f"Error loading model assets: {str(e)}")
        raise RuntimeError(f"Asset loading failed: {str(e)}")

def predict_genre(file_path: Path | str) -> dict:
    """
    Predicts the music genre of a WAV file.
    
    Args:
        file_path: Path to the audio file.
        
    Returns:
        A dictionary containing:
            - predicted_genre (str)
            - confidence (float)
            - top_3 (list of dict)
            - features (dict): Extracted 1D features for explainability/recommendations
            - y_audio (np.ndarray): Preprocessed audio wave
    """
    assets = load_prediction_assets()
    model = assets["model"]
    le = assets["label_encoder"]
    
    # 1. Preprocess audio
    y_audio = preprocess_audio(file_path)
    
    # 2. Extract Mel Spectrogram for CNN
    mel_spec = extract_mel_spectrogram(y_audio, config.SAMPLE_RATE)
    
    # Rescale/pad to fit exactly the target time steps
    expected_time_steps = config.INPUT_SHAPE[1]
    if mel_spec.shape[1] < expected_time_steps:
        pad_width = expected_time_steps - mel_spec.shape[1]
        mel_spec = np.pad(mel_spec, ((0, 0), (0, pad_width)), mode="edge")
    elif mel_spec.shape[1] > expected_time_steps:
        mel_spec = mel_spec[:, :expected_time_steps]
        
    # Format for CNN input (batch_size=1, height, width, channels=1)
    cnn_input = np.expand_dims(mel_spec, axis=(0, -1))
    
    # 3. Predict genre probabilities
    probs = model.predict(cnn_input, verbose=0)[0]
    
    # Get top prediction details
    pred_idx = np.argmax(probs)
    predicted_genre = le.inverse_transform([pred_idx])[0]
    confidence = float(probs[pred_idx])
    
    # Get top 3 predictions
    top_3_indices = np.argsort(probs)[::-1][:3]
    top_3 = []
    for idx in top_3_indices:
        top_3.append({
            "genre": le.inverse_transform([idx])[0],
            "probability": float(probs[idx])
        })
        
    # 4. Extract flat features (for explainability and recommender downstream)
    features = extract_feature_summary(y_audio, config.SAMPLE_RATE)
    
    return {
        "predicted_genre": predicted_genre,
        "confidence": confidence,
        "top_3": top_3,
        "features": features,
        "y_audio": y_audio
    }
