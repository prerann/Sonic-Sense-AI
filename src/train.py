"""
Training module for SonicSense AI.
Includes a synthetic dataset generator, features extraction, CNN model building, 
and training with early stopping, model checkpointing, and evaluation graph saving.
"""

import sys
from pathlib import Path

# Ensure project root is in python path
sys.path.append(str(Path(__file__).resolve().parent.parent))

import logging
import os
import time
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
import joblib
import scipy.io.wavfile as wavfile
import matplotlib.pyplot as plt


# Setup logging
logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
logger = logging.getLogger(__name__)

# Suppress tensorflow warnings
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"
try:
    import tensorflow as tf
    from tensorflow.keras import layers, models, callbacks, optimizers
    HAS_TENSORFLOW = True
except ImportError:
    logger.warning("TensorFlow is not installed/supported. Using scikit-learn CNN emulator fallback.")
    from src import tf_fallback as tf
    from src.tf_fallback import keras, load_model
    layers = keras.layers
    models = keras.models
    callbacks = keras.callbacks
    optimizers = keras.optimizers
    HAS_TENSORFLOW = False

from src import config
from src.preprocessing import preprocess_audio
from src.feature_extraction import extract_mel_spectrogram, extract_feature_summary


def generate_synthetic_audio(genre: str, duration: float = 10.0, sr: int = config.SAMPLE_RATE) -> np.ndarray:
    """
    Generates a synthetic audio wave containing specific acoustic characteristics
    for different musical genres. Used for testing and demonstration.
    """
    t = np.linspace(0, duration, int(sr * duration), endpoint=False)
    
    if genre == "classical":
        # Slow, clean melody (sine waves, low noise)
        signal = 0.5 * np.sin(2 * np.pi * 220 * t) + 0.3 * np.sin(2 * np.pi * 330 * t)
        signal *= 0.5 + 0.5 * np.sin(2 * np.pi * 0.5 * t)
    elif genre == "metal":
        # Fast, heavy distortion (high frequency noise + low bass tone + clipping)
        clean = np.sin(2 * np.pi * 80 * t) + np.sin(2 * np.pi * 120 * t)
        noise = np.random.normal(0, 0.4, len(t))
        signal = clean + noise
        signal = np.clip(signal, -0.8, 0.8)  # Distortion clipping
    elif genre == "pop":
        # Medium tempo, modulated lead, distinct periodic beat
        beat = 0.4 * (np.sin(2 * np.pi * 120 * t) > 0)
        lead = 0.4 * np.sin(2 * np.pi * 440 * t)
        signal = beat + lead
    elif genre == "hiphop":
        # Heavy bass, slow tempo, sharp drum hits
        bass = 0.6 * np.sin(2 * np.pi * 60 * t)
        drums = 0.3 * np.random.normal(0, 1.0, len(t)) * (np.sin(2 * np.pi * 1.5 * t) > 0.96)
        signal = bass + drums
    elif genre == "disco":
        # Fast four-on-the-floor beat
        bass = 0.4 * np.sin(2 * np.pi * 110 * t)
        drums = 0.4 * (np.sin(2 * np.pi * 2.0 * t) > 0.9)
        signal = bass + drums
    elif genre == "jazz":
        # Complex chords, moderate tempo, mild noise
        signal = 0.3 * np.sin(2 * np.pi * 261.63 * t) + 0.2 * np.sin(2 * np.pi * 329.63 * t) + \
                 0.2 * np.sin(2 * np.pi * 392.00 * t) + 0.1 * np.sin(2 * np.pi * 493.88 * t)
    elif genre == "rock":
        # Standard tempo, guitar frequencies, moderate noise
        lead = np.sin(2 * np.pi * 150 * t) + 0.3 * np.sin(2 * np.pi * 300 * t)
        noise = np.random.normal(0, 0.15, len(t))
        signal = lead + noise
    elif genre == "reggae":
        # Slow offbeat bass and chords
        signal = 0.5 * np.sin(2 * np.pi * 70 * t) * (np.sin(2 * np.pi * 1.0 * t) < -0.5)
    elif genre == "country":
        # Clean acoustic tone
        signal = 0.4 * np.sin(2 * np.pi * 587.33 * t) + 0.2 * np.sin(2 * np.pi * 880 * t)
    elif genre == "blues":
        # Expressive sliding frequencies
        f = 196.0 + 50.0 * np.sin(2 * np.pi * 0.2 * t)
        signal = 0.5 * np.sin(2 * np.pi * f * t)
    else:
        signal = np.random.normal(0, 0.2, len(t))
        
    # Standardize amplitude
    max_val = np.max(np.abs(signal))
    if max_val > 0:
        signal /= max_val
        
    return signal

def prepare_dataset(files_per_genre: int = 5):
    """
    Checks the dataset folder. If empty, generates synthetic WAV files.
    """
    logger.info("Checking dataset folder...")
    dataset_has_files = False
    
    for genre in config.GENRES:
        genre_dir = config.DATASET_DIR / genre
        genre_dir.mkdir(parents=True, exist_ok=True)
        wav_files = list(genre_dir.glob("*.wav"))
        if len(wav_files) > 0:
            dataset_has_files = True
            
    if not dataset_has_files:
        logger.info("No audio files found. Generating a synthetic dataset for demonstration...")
        for genre in config.GENRES:
            genre_dir = config.DATASET_DIR / genre
            for i in range(files_per_genre):
                file_path = genre_dir / f"synthetic_{genre}_{i}.wav"
                audio_data = generate_synthetic_audio(genre)
                # Convert float32 [-1.0, 1.0] to int16 for WAV file saving
                audio_int16 = (audio_data * 32767).astype(np.int16)
                wavfile.write(str(file_path), config.SAMPLE_RATE, audio_int16)
        logger.info("Synthetic dataset creation complete.")
        
        # Also create a few sample audio files in sample_audio for testing the Streamlit app
        logger.info("Generating sample files in sample_audio...")
        for genre in ["classical", "metal", "pop"]:
            sample_file = config.SAMPLE_AUDIO_DIR / f"sample_{genre}.wav"
            audio_data = generate_synthetic_audio(genre)
            audio_int16 = (audio_data * 32767).astype(np.int16)
            wavfile.write(str(sample_file), config.SAMPLE_RATE, audio_int16)

def load_and_extract_all_features():
    """
    Loops through the dataset directory, preprocesses WAV files,
    extracts 2D Mel Spectrograms for the CNN, and 1D summary features
    for explainability/recommendations.
    """
    X_cnn = []
    y_labels = []
    flat_features_list = []
    
    logger.info("Starting feature extraction from dataset...")
    
    for genre in config.GENRES:
        genre_dir = config.DATASET_DIR / genre
        wav_files = list(genre_dir.glob("*.wav"))
        logger.info(f"Processing genre: {genre} ({len(wav_files)} files)")
        
        for file_path in wav_files:
            try:
                # 1. Preprocess audio
                y = preprocess_audio(file_path)
                
                # 2. Extract Mel Spectrogram (for CNN)
                mel_spec = extract_mel_spectrogram(y, config.SAMPLE_RATE)
                
                # Verify shape matching config.INPUT_SHAPE (N_MELS, TIME_STEPS)
                # If shape differs slightly due to rounding, force standard dimensions
                expected_time_steps = config.INPUT_SHAPE[1]
                if mel_spec.shape[1] < expected_time_steps:
                    pad_width = expected_time_steps - mel_spec.shape[1]
                    mel_spec = np.pad(mel_spec, ((0, 0), (0, pad_width)), mode="edge")
                elif mel_spec.shape[1] > expected_time_steps:
                    mel_spec = mel_spec[:, :expected_time_steps]
                
                # Add channel dimension
                mel_spec_input = np.expand_dims(mel_spec, axis=-1)
                
                # 3. Extract Flat Feature Summary (for XAI & recommendations)
                summary = extract_feature_summary(y, config.SAMPLE_RATE)
                summary["genre"] = genre
                summary["filename"] = file_path.name
                
                X_cnn.append(mel_spec_input)
                y_labels.append(genre)
                flat_features_list.append(summary)
            except Exception as e:
                logger.error(f"Failed to process file {file_path.name}: {str(e)}")
                
    X_cnn = np.array(X_cnn)
    y_labels = np.array(y_labels)
    df_features = pd.DataFrame(flat_features_list)
    
    logger.info(f"Extraction completed. Extracted {len(X_cnn)} samples.")
    return X_cnn, y_labels, df_features

def build_cnn_model(input_shape: tuple, num_classes: int) -> models.Sequential:
    """
    Constructs a 2D CNN model for audio classification using Keras.
    """
    model = models.Sequential([
        layers.Input(shape=input_shape),
        
        # Block 1
        layers.Conv2D(32, (3, 3), activation="relu", padding="same"),
        layers.BatchNormalization(),
        layers.MaxPooling2D((2, 2)),
        layers.Dropout(0.25),
        
        # Block 2
        layers.Conv2D(64, (3, 3), activation="relu", padding="same"),
        layers.BatchNormalization(),
        layers.MaxPooling2D((2, 2)),
        layers.Dropout(0.25),
        
        # Block 3
        layers.Conv2D(128, (3, 3), activation="relu", padding="same"),
        layers.BatchNormalization(),
        layers.MaxPooling2D((2, 2)),
        layers.Dropout(0.3),
        
        # Fully Connected Block
        layers.Flatten(),
        layers.Dense(256, activation="relu"),
        layers.BatchNormalization(),
        layers.Dropout(0.5),
        layers.Dense(num_classes, activation="softmax")
    ])
    
    return model

def compute_genre_statistics(df_features: pd.DataFrame):
    """
    Computes average audio features (means and variances) for each genre.
    Saves to models directory to drive the Explainable AI module.
    """
    # Group by genre and compute average of numeric columns
    numeric_cols = [c for c in df_features.columns if c not in ["genre", "filename"]]
    genre_stats = df_features.groupby("genre")[numeric_cols].mean().to_dict(orient="index")
    
    # Save statistics
    joblib.dump(genre_stats, config.GENRE_STATS_PATH)
    logger.info(f"Saved genre feature statistics to {config.GENRE_STATS_PATH}")
    
    # Save the database of references for Recommendations
    # Also save the scaler used for recommendations
    scaler = StandardScaler()
    feature_matrix = df_features[numeric_cols].values
    scaler.fit(feature_matrix)
    joblib.dump(scaler, config.SCALER_PATH)
    logger.info(f"Saved feature scaler to {config.SCALER_PATH}")
    
    # Save reference database (normalized features)
    scaled_features = scaler.transform(feature_matrix)
    df_scaled = pd.DataFrame(scaled_features, columns=numeric_cols)
    df_scaled["genre"] = df_features["genre"]
    df_scaled["filename"] = df_features["filename"]
    
    db_path = config.MODELS_DIR / "recommendation_db.joblib"
    joblib.dump(df_scaled, db_path)
    logger.info(f"Saved recommendation database to {db_path}")

def train_pipeline():
    """
    Complete pipeline to load dataset, compile, train, and save the CNN model.
    """
    start_time = time.time()
    
    # 1. Prepare directory and check dataset
    prepare_dataset()
    
    # 2. Extract features
    X, y, df_features = load_and_extract_all_features()
    
    if len(X) == 0:
        raise RuntimeError("No training samples extracted. Check dataset files.")
        
    # 3. Label encoding
    label_encoder = LabelEncoder()
    # Fit label encoder on all config.GENRES to ensure indexing order matches config
    label_encoder.fit(config.GENRES)
    y_encoded = label_encoder.transform(y)
    
    # Save Label Encoder
    joblib.dump(label_encoder, config.LABEL_ENCODER_PATH)
    logger.info(f"Saved label encoder to {config.LABEL_ENCODER_PATH}")
    
    # 4. Save genre statistical benchmarks
    compute_genre_statistics(df_features)
    
    # 5. Train/Val Split
    X_train, X_val, y_train, y_val = train_test_split(
        X, y_encoded, test_size=config.VAL_SPLIT, random_state=42, stratify=y_encoded
    )
    
    logger.info(f"Train set: {X_train.shape}, Validation set: {X_val.shape}")
    
    # 6. Build model
    model = build_cnn_model(config.INPUT_SHAPE, len(config.GENRES))
    model.compile(
        optimizer=optimizers.Adam(learning_rate=config.LEARNING_RATE),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"]
    )
    model.summary()
    
    # 7. Callbacks
    checkpoint = callbacks.ModelCheckpoint(
        str(config.MODEL_PATH),
        monitor="val_accuracy",
        save_best_only=True,
        mode="max",
        verbose=1
    )
    early_stopping = callbacks.EarlyStopping(
        monitor="val_loss",
        patience=config.EARLY_STOPPING_PATIENCE,
        restore_best_weights=True,
        verbose=1
    )
    
    # 8. Train the model
    logger.info("Starting CNN training...")
    history = model.fit(
        X_train, y_train,
        validation_data=(X_val, y_val),
        epochs=config.EPOCHS,
        batch_size=config.BATCH_SIZE,
        callbacks=[checkpoint, early_stopping],
        verbose=1
    )
    
    # Explicitly save model to disk
    logger.info(f"Saving model to {config.MODEL_PATH}...")
    model.save(config.MODEL_PATH)

    
    # 9. Plot and save training logs
    plt.figure(figsize=(12, 5))
    
    plt.subplot(1, 2, 1)
    plt.plot(history.history["loss"], label="Train Loss")
    plt.plot(history.history["val_loss"], label="Val Loss")
    plt.title("Model Loss")
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.legend()
    plt.grid(True)
    
    plt.subplot(1, 2, 2)
    plt.plot(history.history["accuracy"], label="Train Accuracy")
    plt.plot(history.history["val_accuracy"], label="Val Accuracy")
    plt.title("Model Accuracy")
    plt.xlabel("Epoch")
    plt.ylabel("Accuracy")
    plt.legend()
    plt.grid(True)
    
    history_plot_path = config.OUTPUT_DIR / "training_history.png"
    plt.tight_layout()
    plt.savefig(history_plot_path)
    plt.close()
    logger.info(f"Training curves saved to {history_plot_path}")
    
    elapsed_time = time.time() - start_time
    logger.info(f"Training completed successfully in {elapsed_time:.2f} seconds.")

if __name__ == "__main__":
    train_pipeline()
