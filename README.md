# SonicSense AI: Music Intelligence Platform

SonicSense AI is a production-ready, modular, end-to-end AI-powered Music Intelligence Platform. It processes audio tracks, performs Deep Learning music genre classification (CNN), renders interactive waveforms and spectrogram dashboards, explains classifications using feature benchmarks, provides content-based recommendations, and generates comprehensive PDF analysis reports.

---

## 🚀 Key Features

1.  **Audio Preprocessing Pipeline**: Automatic resampling (22050Hz, mono), peak amplitude normalization, and fixed window padding/truncation (10 seconds).
2.  **Acoustic Feature Extraction**: Extracts Mel Spectrograms, MFCCs, Chroma pitches, Spectral Centroid (brightness), Spectral Bandwidth, Zero Crossing Rate (ZCR), RMS energy, and Tempo (BPM).
3.  **2D CNN Classifier**: A deep learning model built with TensorFlow/Keras that processes spectral frequency maps (Mel Spectrograms) to detect structural and stylistic genre markers.
4.  **Automatic Synthetic Dataset Generator**: Ingests, labels, and trains on custom files, or automatically synthesizes rich multi-genre WAV signals for fast local execution without downloading huge datasets first.
5.  **Explainable AI (XAI)**: Compares track features against statistical genre baselines (e.g. brightness, rhythm, volume intensity) to provide clear human-readable logic explaining prediction attributions.
6.  **Distance-Based Recommender**: Measures cosine or Euclidean feature similarities across reference databases to suggest similar songs.
7.  **Interactive Visualizations**: Render downsampled waveforms, zoomable spectrograms, and feature radar comparison graphs using Plotly in dark-theme layouts.
8.  **PDF Intelligence Reports**: Assembles results, metrics, static charts, and explainability text into downloadable PDF documents using ReportLab.

---

## 📁 Project Directory Structure

```
SonicSense-AI/
│
├── dataset/                    # Music files for training (e.g., GTZAN or synthesized)
├── models/                     # Saved CNN model, scaler, and label encoder
├── notebooks/                  # Experimental Jupyter notebooks
├── src/                        # Modular source code
│   ├── config.py               # Central configuration (hyperparameters, paths)
│   ├── utils.py                # Logging, file operations, PDF report generation
│   ├── preprocessing.py        # Audio resampling, noise normalization, padding
│   ├── feature_extraction.py   # Extract spectrograms, MFCCs, Chroma, spectral features
│   ├── train.py                # CNN training script (TensorFlow/Keras, EarlyStopping)
│   ├── predict.py              # Inference pipeline for files
│   ├── visualization.py        # Waveform, Spectrogram, MFCC, and feature comparison plots
│   ├── explainability.py       # Explainable AI (XAI) feature comparisons
│   └── recommendation.py       # Distance-based song and genre recommendations
│
├── app/                        # Streamlit web application
│   └── streamlit_app.py
│
├── output/                     # Generated PDFs and visualization images
├── images/                     # UI assets and screenshots
├── sample_audio/               # Demo audio files
├── requirements.txt            # Python dependencies
└── README.md                   # Setup and usage guide
```

---

## 🛠️ Installation & Setup

1.  **Clone the project** and ensure you have Python 3.12+ installed.
2.  **Install dependencies** using pip:
    ```bash
    pip install -r requirements.txt
    ```

---

## 🚂 How to Run Training

To train the CNN model, run the training script:
```bash
python src/train.py
```
*Note: If the `dataset/` folder is empty, the training pipeline will automatically synthesize a mock multi-genre dataset (50 tracks total) and save sample WAVs in the `sample_audio/` folder to bootstrap your local environment instantly.*

---

## 💻 Deploying the Streamlit Web Dashboard

Once the model has been trained and model assets are saved in `models/`, start the Streamlit application:
```bash
streamlit run app/streamlit_app.py
```
This launches a dark-themed interactive application in your browser (typically at `http://localhost:8501`), where you can:
- Upload any WAV file or test with the automatically generated sample audios.
- Listen to tracks and examine their waveforms, spectrograms, and MFCC matrices.
- Classify the track and review top candidates.
- Inspect the Explainable AI attribution report and radar benchmark graphs.
- View recommendation lists.
- Click "Generate PDF Report" to download a compiled analysis sheet.
