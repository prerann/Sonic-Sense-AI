"""
Visualization module for SonicSense AI.
Provides interactive Plotly visualizations for the Streamlit web dashboard
and static Matplotlib visualizations for saving to disk and embedding in PDF reports.
"""

import logging
import numpy as np
import matplotlib.pyplot as plt
import librosa.display
import plotly.graph_objects as go
import plotly.express as px
from src import config

logger = logging.getLogger(__name__)

# Apply a dark theme styling for Matplotlib plots to keep clean aesthetic
plt.style.use("dark_background")

# ==============================================================================
# 1. Waveform Plots
# ==============================================================================

def plot_waveform(y: np.ndarray, sr: int = config.SAMPLE_RATE, use_plotly: bool = True) -> go.Figure | plt.Figure:
    """
    Plots the amplitude envelope (waveform) of the audio.
    Downsamples data for performance.
    """
    # Downsample audio array for faster rendering (keep 1 sample every 100 to 200 samples)
    downsample_factor = 200
    y_downsampled = y[::downsample_factor]
    time_axis = np.arange(len(y_downsampled)) * downsample_factor / sr
    
    if use_plotly:
        fig = go.Figure()
        fig.add_trace(go.Scatter(
            x=time_axis,
            y=y_downsampled,
            mode="lines",
            name="Amplitude",
            line=dict(color="#1DB954", width=1.5)  # Premium neon green color
        ))
        fig.update_layout(
            title="Audio Waveform (Amplitude)",
            xaxis_title="Time (seconds)",
            yaxis_title="Amplitude",
            template="plotly_dark",
            height=300,
            margin=dict(l=20, r=20, t=40, b=20),
            plot_bgcolor="rgba(0,0,0,0)",
            paper_bgcolor="rgba(0,0,0,0)"
        )
        return fig
    else:
        fig, ax = plt.subplots(figsize=(8, 3))
        ax.plot(time_axis, y_downsampled, color="#1DB954", alpha=0.8, linewidth=1.0)
        ax.set_title("Audio Waveform", fontsize=10, fontweight="bold", color="white")
        ax.set_xlabel("Time (seconds)", fontsize=8, color="#cccccc")
        ax.set_ylabel("Amplitude", fontsize=8, color="#cccccc")
        ax.grid(True, color="#333333", linestyle="--", alpha=0.5)
        ax.tick_params(colors="#cccccc", labelsize=8)
        fig.patch.set_facecolor("#121212")
        ax.set_facecolor("#121212")
        plt.tight_layout()
        return fig

# ==============================================================================
# 2. Spectrogram Plots
# ==============================================================================

def plot_spectrogram(mel_spec_db: np.ndarray, sr: int = config.SAMPLE_RATE, use_plotly: bool = True) -> go.Figure | plt.Figure:
    """
    Plots the Mel Spectrogram showing frequency intensity over time.
    """
    if use_plotly:
        # Downsample time dimension to speed up plotly rendering
        step = 2
        spec_downsampled = mel_spec_db[:, ::step]
        
        times = np.arange(spec_downsampled.shape[1]) * config.HOP_LENGTH * step / sr
        freqs = librosa.mel_frequencies(n_mels=config.N_MELS, fmin=0.0, fmax=sr/2)
        
        fig = go.Figure(data=go.Heatmap(
            z=spec_downsampled,
            x=times,
            y=freqs,
            colorscale="Viridis",
            colorbar=dict(title="dB")
        ))
        fig.update_layout(
            title="Mel Spectrogram (dB)",
            xaxis_title="Time (seconds)",
            yaxis_title="Frequency (Hz)",
            template="plotly_dark",
            height=350,
            margin=dict(l=20, r=20, t=40, b=20)
        )
        return fig
    else:
        fig, ax = plt.subplots(figsize=(8, 4))
        img = librosa.display.specshow(
            mel_spec_db,
            sr=sr,
            hop_length=config.HOP_LENGTH,
            x_axis="time",
            y_axis="mel",
            ax=ax,
            cmap="viridis"
        )
        fig.colorbar(img, ax=ax, format="%+2.0f dB")
        ax.set_title("Mel Spectrogram", fontsize=10, fontweight="bold", color="white")
        ax.set_xlabel("Time", fontsize=8, color="#cccccc")
        ax.set_ylabel("Frequency (Hz)", fontsize=8, color="#cccccc")
        ax.tick_params(colors="#cccccc", labelsize=8)
        fig.patch.set_facecolor("#121212")
        ax.set_facecolor("#121212")
        plt.tight_layout()
        return fig

# ==============================================================================
# 3. MFCC Plots
# ==============================================================================

def plot_mfcc(mfcc: np.ndarray, sr: int = config.SAMPLE_RATE, use_plotly: bool = True) -> go.Figure | plt.Figure:
    """
    Plots the Mel-Frequency Cepstral Coefficients heatmap.
    """
    if use_plotly:
        # Downsample time dimension
        step = 2
        mfcc_down = mfcc[:, ::step]
        times = np.arange(mfcc_down.shape[1]) * config.HOP_LENGTH * step / sr
        
        fig = go.Figure(data=go.Heatmap(
            z=mfcc_down,
            x=times,
            y=list(range(1, config.N_MFCC + 1)),
            colorscale="Cividis",
            colorbar=dict(title="Coeff Value")
        ))
        fig.update_layout(
            title="MFCC Heatmap",
            xaxis_title="Time (seconds)",
            yaxis_title="MFCC Coefficients",
            template="plotly_dark",
            height=350,
            margin=dict(l=20, r=20, t=40, b=20)
        )
        return fig
    else:
        fig, ax = plt.subplots(figsize=(8, 3.5))
        img = librosa.display.specshow(
            mfcc,
            sr=sr,
            hop_length=config.HOP_LENGTH,
            x_axis="time",
            ax=ax,
            cmap="cividis"
        )
        fig.colorbar(img, ax=ax)
        ax.set_title("MFCC (Mel-Frequency Cepstral Coefficients)", fontsize=10, fontweight="bold", color="white")
        ax.set_xlabel("Time", fontsize=8, color="#cccccc")
        ax.set_ylabel("Coefficients", fontsize=8, color="#cccccc")
        ax.tick_params(colors="#cccccc", labelsize=8)
        fig.patch.set_facecolor("#121212")
        ax.set_facecolor("#121212")
        plt.tight_layout()
        return fig

# ==============================================================================
# 4. Feature Benchmark Comparison Plots
# ==============================================================================

def plot_genre_comparison(features: dict, predicted_genre: str, genre_stats: dict, use_plotly: bool = True) -> go.Figure | plt.Figure:
    """
    Creates a radar chart or comparative bar chart comparing the input track's normalized features 
    against the benchmark features of the predicted genre.
    """
    metrics = ["tempo", "rms_mean", "spectral_centroid_mean", "zcr_mean"]
    labels = ["Tempo (BPM)", "Energy (RMS)", "Brightness (Hz)", "Noisiness (ZCR)"]
    
    # Extract track values
    track_vals = [features.get(m, 0.0) for m in metrics]
    
    # Extract genre averages
    genre_vals = []
    if genre_stats and predicted_genre in genre_stats:
        stats = genre_stats[predicted_genre]
        genre_vals = [stats.get(m, 0.0) for m in metrics]
    else:
        # Fallbacks
        genre_vals = track_vals
        
    # Standardize values for plotting (scale track relative to genre averages)
    # We will normalize so that genre_val represents 1.0 (100% benchmark)
    norm_track = []
    norm_genre = [1.0] * len(metrics)
    
    for tv, gv in zip(track_vals, genre_vals):
        if gv > 0:
            norm_track.append(tv / gv)
        else:
            norm_track.append(1.0)
            
    if use_plotly:
        # Plotly Radar Chart
        fig = go.Figure()
        
        # Add Track trace
        fig.add_trace(go.Scatterpolar(
            r=norm_track,
            theta=labels,
            fill="toself",
            name="Uploaded Track",
            line=dict(color="#1DB954"),
            fillcolor="rgba(29, 185, 84, 0.3)"
        ))
        
        # Add Genre Benchmark trace
        fig.add_trace(go.Scatterpolar(
            r=norm_genre,
            theta=labels,
            fill="toself",
            name=f"{predicted_genre.upper()} Benchmark",
            line=dict(color="#9b59b6", dash="dash"),
            fillcolor="rgba(155, 89, 182, 0.1)"
        ))
        
        fig.update_layout(
            polar=dict(
                radialaxis=dict(
                    visible=True,
                    range=[0, max(2.0, max(norm_track) * 1.2)],
                    tickvals=[0.5, 1.0, 1.5, 2.0],
                    ticktext=["50%", "Benchmark", "150%", "200%"]
                ),
                gridshape="circular"
            ),
            title=f"Acoustic Signature vs. {predicted_genre.upper()} Profile",
            template="plotly_dark",
            height=380,
            margin=dict(l=40, r=40, t=50, b=40)
        )
        return fig
    else:
        # Matplotlib Grouped Bar Chart (highly suited for PDF reports)
        fig, ax = plt.subplots(figsize=(6, 3.5))
        
        x = np.arange(len(labels))
        width = 0.35
        
        rects1 = ax.bar(x - width/2, norm_track, width, label="Uploaded Track", color="#1DB954", alpha=0.8)
        rects2 = ax.bar(x + width/2, norm_genre, width, label="Genre Benchmark", color="#9b59b6", alpha=0.6, hatch="//")
        
        ax.set_ylabel("Relative Scale", fontsize=8, color="#cccccc")
        ax.set_title(f"Acoustic Features Compared to {predicted_genre.upper()} Benchmark", fontsize=10, fontweight="bold", color="white")
        ax.set_xticks(x)
        ax.set_xticklabels(labels, fontsize=8, color="#cccccc")
        ax.legend(fontsize=8, facecolor="#121212", edgecolor="none", labelcolor="white")
        
        # Set horizontal line at 1.0 (benchmark line)
        ax.axhline(1.0, color="gray", linestyle="--", linewidth=0.8, alpha=0.7)
        
        ax.grid(True, color="#333333", linestyle=":", alpha=0.5, axis="y")
        ax.tick_params(colors="#cccccc", labelsize=8)
        
        fig.patch.set_facecolor("#121212")
        ax.set_facecolor("#121212")
        plt.tight_layout()
        return fig
