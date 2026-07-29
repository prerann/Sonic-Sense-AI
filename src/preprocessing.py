"""
Preprocessing module for SonicSense AI.
Handles loading, resampling, peak-amplitude normalization, and padding or truncation of audio files.
"""

import logging
from pathlib import Path
import librosa
import numpy as np
from src import config

# Setup logging
logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
logger = logging.getLogger(__name__)

def load_audio(file_path: Path | str, sr: int = config.SAMPLE_RATE) -> tuple[np.ndarray, int]:
    """
    Loads an audio file and resamples it to the target sampling rate.
    
    Args:
        file_path: Path to the audio file.
        sr: The sampling rate to resample the audio to.
        
    Returns:
        A tuple of (audio_time_series, sampling_rate).
    """
    path_obj = Path(file_path)
    if not path_obj.exists():
        raise FileNotFoundError(f"Audio file not found: {path_obj}")
        
    try:
        # Load audio with librosa (resamples to target sr automatically)
        y, loaded_sr = librosa.load(str(path_obj), sr=sr, mono=config.MONO)
        logger.info(f"Successfully loaded audio from {path_obj.name} at sr={loaded_sr}Hz")
        return y, loaded_sr
    except Exception as e:
        logger.error(f"Error loading audio file {path_obj.name}: {str(e)}")
        raise RuntimeError(f"Failed to load audio: {str(e)}")

def normalize_audio(y: np.ndarray) -> np.ndarray:
    """
    Applies peak amplitude normalization to the audio signal.
    Prevents clipping and ensures standard signal levels.
    
    Args:
        y: Audio time series.
        
    Returns:
        Normalized audio time series.
    """
    max_val = np.max(np.abs(y))
    if max_val > 0:
        return y / max_val
    return y

def pad_truncate_audio(y: np.ndarray, sr: int = config.SAMPLE_RATE, duration: int = config.DURATION) -> np.ndarray:
    """
    Pads or truncates an audio signal to match the exact target duration.
    
    Args:
        y: Audio time series.
        sr: Sampling rate.
        duration: Target duration in seconds.
        
    Returns:
        Audio time series of shape (sr * duration,).
    """
    target_len = sr * duration
    curr_len = len(y)
    
    if curr_len < target_len:
        # Pad with zeros
        padding = target_len - curr_len
        y_processed = np.pad(y, (0, padding), mode="constant")
        logger.debug(f"Padded audio from {curr_len} to {target_len} samples")
    elif curr_len > target_len:
        # Truncate
        y_processed = y[:target_len]
        logger.debug(f"Truncated audio from {curr_len} to {target_len} samples")
    else:
        y_processed = y
        
    return y_processed

def preprocess_audio(file_path: Path | str) -> np.ndarray:
    """
    Runs the complete preprocessing pipeline on a file: load, normalize, and pad/truncate.
    
    Args:
        file_path: Path to the audio file.
        
    Returns:
        Fully preprocessed audio time series of standard length.
    """
    y, sr = load_audio(file_path, sr=config.SAMPLE_RATE)
    y_norm = normalize_audio(y)
    y_final = pad_truncate_audio(y_norm, sr=sr, duration=config.DURATION)
    return y_final
