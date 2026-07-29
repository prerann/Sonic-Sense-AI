"""
Feature extraction module for SonicSense AI.
Extracts spectral, temporal, and rhythmic characteristics of audio signals.
"""

import logging
import librosa
import numpy as np
from src import config

logger = logging.getLogger(__name__)

def extract_mel_spectrogram(y: np.ndarray, sr: int = config.SAMPLE_RATE) -> np.ndarray:
    """
    Extracts the Mel Spectrogram in decibels.
    
    Args:
        y: Audio time series.
        sr: Sampling rate.
        
    Returns:
        A 2D numpy array representing the Mel Spectrogram in log scale (dB)
        with shape (config.N_MELS, T).
    """
    # Calculate mel spectrogram
    mel_spec = librosa.feature.melspectrogram(
        y=y,
        sr=sr,
        n_fft=config.N_FFT,
        hop_length=config.HOP_LENGTH,
        n_mels=config.N_MELS
    )
    # Convert to log scale (dB)
    mel_spec_db = librosa.power_to_db(mel_spec, ref=np.max)
    return mel_spec_db

def extract_mfcc(y: np.ndarray, sr: int = config.SAMPLE_RATE) -> np.ndarray:
    """
    Extracts Mel-Frequency Cepstral Coefficients (MFCCs).
    
    Args:
        y: Audio time series.
        sr: Sampling rate.
        
    Returns:
        A 2D numpy array of MFCC features of shape (config.N_MFCC, T).
    """
    mfcc = librosa.feature.mfcc(
        y=y,
        sr=sr,
        n_mfcc=config.N_MFCC,
        n_fft=config.N_FFT,
        hop_length=config.HOP_LENGTH
    )
    return mfcc

def extract_feature_summary(y: np.ndarray, sr: int = config.SAMPLE_RATE) -> dict:
    """
    Extracts mean and variance of key audio features to represent as a 1D vector.
    This includes: MFCCs, Chroma, Mel Spectrogram, Spectral Centroid,
    Spectral Bandwidth, Zero Crossing Rate, RMS, and Tempo.
    
    Args:
        y: Audio time series.
        sr: Sampling rate.
        
    Returns:
        A dictionary containing scalar features (means and variances) suitable
        for metadata summaries, recommendations, and explainable AI profiles.
    """
    features = {}
    
    try:
        # 1. Zero Crossing Rate (ZCR)
        zcr = librosa.feature.zero_crossing_rate(y=y, frame_length=config.N_FFT, hop_length=config.HOP_LENGTH)
        features["zcr_mean"] = float(np.mean(zcr))
        features["zcr_var"] = float(np.var(zcr))
        
        # 2. RMS Energy (Volume)
        rms = librosa.feature.rms(y=y, frame_length=config.N_FFT, hop_length=config.HOP_LENGTH)
        features["rms_mean"] = float(np.mean(rms))
        features["rms_var"] = float(np.var(rms))
        
        # 3. Spectral Centroid (Brightness)
        spectral_centroid = librosa.feature.spectral_centroid(y=y, sr=sr, n_fft=config.N_FFT, hop_length=config.HOP_LENGTH)
        features["spectral_centroid_mean"] = float(np.mean(spectral_centroid))
        features["spectral_centroid_var"] = float(np.var(spectral_centroid))
        
        # 4. Spectral Bandwidth (Frequency Spread)
        spectral_bandwidth = librosa.feature.spectral_bandwidth(y=y, sr=sr, n_fft=config.N_FFT, hop_length=config.HOP_LENGTH)
        features["spectral_bandwidth_mean"] = float(np.mean(spectral_bandwidth))
        features["spectral_bandwidth_var"] = float(np.var(spectral_bandwidth))
        
        # 5. Chroma Features (Harmonics/Pitch)
        chroma = librosa.feature.chroma_stft(y=y, sr=sr, n_fft=config.N_FFT, hop_length=config.HOP_LENGTH)
        for i in range(12):
            features[f"chroma_{i}_mean"] = float(np.mean(chroma[i]))
            features[f"chroma_{i}_var"] = float(np.var(chroma[i]))
            
        # 6. MFCCs
        mfccs = extract_mfcc(y, sr)
        for i in range(config.N_MFCC):
            features[f"mfcc_{i}_mean"] = float(np.mean(mfccs[i]))
            features[f"mfcc_{i}_var"] = float(np.var(mfccs[i]))
            
        # 7. Tempo (BPM)
        # Handle deprecation/version changes in librosa
        try:
            onset_env = librosa.onset.onset_strength(y=y, sr=sr, hop_length=config.HOP_LENGTH)
            tempo = librosa.feature.tempo(onset_envelope=onset_env, sr=sr, hop_length=config.HOP_LENGTH)
            features["tempo"] = float(tempo[0])
        except Exception:
            # Fallback
            tempo = librosa.beat.tempo(y=y, sr=sr, hop_length=config.HOP_LENGTH)
            features["tempo"] = float(tempo[0])
            
        # 8. Mel Spectrogram Summary
        mel_spec = extract_mel_spectrogram(y, sr)
        features["mel_spec_mean"] = float(np.mean(mel_spec))
        features["mel_spec_var"] = float(np.var(mel_spec))
        
    except Exception as e:
        logger.error(f"Error during feature extraction: {str(e)}")
        raise RuntimeError(f"Feature extraction failed: {str(e)}")
        
    return features
