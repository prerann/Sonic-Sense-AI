"""
Streamlit Web Application for SonicSense AI.

"""

import sys
from pathlib import Path
import os
import joblib

# Ensure project root is in python path
sys.path.append(str(Path(__file__).resolve().parent.parent))

import streamlit as st
import numpy as np
import pandas as pd
import plotly.express as px

from src import config
from src.predict import predict_genre, load_prediction_assets
from src.feature_extraction import extract_mel_spectrogram
from src.visualization import plot_waveform, plot_spectrogram, plot_mfcc, plot_genre_comparison
from src.explainability import generate_explanation
from src.recommendation import recommend_similar_tracks
from src.utils import generate_pdf_report


# ==============================================================================
# Page Configuration & Aesthetics
# ==============================================================================
st.set_page_config(
    page_title="SonicSense AI - Music Intelligence",
    page_icon="🎵",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Premium Spotify-Style Dark CSS Styles
st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=Outfit:wght@300;400;600;800&family=Space+Mono&display=swap');
    
    /* Hide Streamlit top header bar (containing double collapse arrows), menu, and footer */
    [data-testid="stHeader"] {
        display: none !important;
    }
    #MainMenu {
        visibility: hidden !important;
    }
    footer {
        visibility: hidden !important;
    }
    
    /* Font Family overrides */
    .stApp, .stApp * {
        font-family: 'Outfit', sans-serif;
    }

    
    /* Header branding */
    .main-title {
        font-family: 'Outfit', sans-serif;
        font-weight: 800;
        background: linear-gradient(135deg, #1DB954 0%, #1abc9c 50%, #9b59b6 100%);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        font-size: 3rem;
        margin-bottom: 0rem;
        letter-spacing: -1.5px;
    }
    
    .subtitle {
        color: #b3b3b3 !important;
        font-size: 1.1rem;
        margin-top: 0rem;
        margin-bottom: 2rem;
    }
    
    /* Spotify Rounded Cards */
    .custom-card {
        background-color: #181818 !important;
        border: 1px solid #282828 !important;
        border-radius: 8px;
        padding: 24px;
        box-shadow: 0 4px 60px rgba(0, 0, 0, 0.5);
        margin-bottom: 20px;
        transition: background-color 0.3s ease, border-color 0.3s ease;
    }
    .custom-card:hover {
        background-color: #282828 !important;
        border-color: #3e3e3e !important;
    }
    
    .card-header {
        font-size: 0.85rem;
        color: #b3b3b3 !important;
        text-transform: uppercase;
        font-weight: 600;
        margin-bottom: 8px;
        letter-spacing: 0.5px;
    }
    
    .card-value {
        font-size: 2.2rem;
        font-weight: 800;
        color: #1DB954 !important;
    }
    
    /* Alert cards custom styles */
    .status-badge {
        display: inline-block;
        padding: 6px 14px;
        border-radius: 20px;
        font-weight: 600;
        font-size: 0.85rem;
    }
    
    .success-badge {
        background-color: rgba(29, 185, 84, 0.15);
        color: #1DB954 !important;
        border: 1px solid rgba(29, 185, 84, 0.4);
    }
    
    .info-badge {
        background-color: rgba(155, 89, 182, 0.15);
        color: #a29bfe !important;
        border: 1px solid rgba(155, 89, 182, 0.4);
    }
    
    /* Custom Scrollbar styling */
    ::-webkit-scrollbar {
        width: 8px;
        height: 8px;
    }
    ::-webkit-scrollbar-track {
        background: #121212;
    }
    ::-webkit-scrollbar-thumb {
        background: #282828;
        border-radius: 4px;
    }
    ::-webkit-scrollbar-thumb:hover {
        background: #3e3e3e;
    }
</style>
""", unsafe_allow_html=True)


# ==============================================================================
# Helper functions & Session State
# ==============================================================================

@st.cache_resource
def get_cached_assets():
    """
    Loads model assets once and caches them to avoid repeated model loading.
    """
    try:
        return load_prediction_assets()
    except Exception as e:
        st.error(
            f"Could not load AI models. Please run the training pipeline first to save assets.\n\nError: {str(e)}"
        )
        return None

# Initialize session state variables if they do not exist
if "processed" not in st.session_state:
    st.session_state.processed = False
if "audio_path" not in st.session_state:
    st.session_state.audio_path = None
if "audio_name" not in st.session_state:
    st.session_state.audio_name = None
if "prediction_results" not in st.session_state:
    st.session_state.prediction_results = None

# Cache model assets
assets = get_cached_assets()

# ==============================================================================
# Sidebar Navigation
# ==============================================================================
with st.sidebar:
    st.image("https://img.icons8.com/nolan/96/music.png", width=70)
    st.markdown("<h2 style='color:#1DB954; margin-top:0px;'>SonicSense AI</h2>", unsafe_allow_html=True)
    st.markdown("---")
    
    # Page radio select menu
    page = st.radio(
        "Navigation",
        [
            "🏠 Dashboard & Upload",
            "📊 Audio Visualizations",
            "🧠 Genre Classifier & XAI",
            "🎶 Recommender System",
            "📥 Export PDF Report"
        ]
    )
    
    st.markdown("---")
    # Display Platform Status
    st.markdown("### Platform Status")
    if assets:
        st.markdown('<div class="status-badge success-badge">🟢 Model Loaded Successfully</div>', unsafe_allow_html=True)
    else:
        st.markdown('<div class="status-badge info-badge">🔴 Models Missing</div>', unsafe_allow_html=True)
        
    st.markdown("<div style='font-size:0.8rem; color:#666666; margin-top:15px;'>SonicSense AI v1.0.0<br>Deep Learning Music Classifier</div>", unsafe_allow_html=True)

# ==============================================================================
# Main Page Render Logic
# ==============================================================================

st.markdown('<h1 class="main-title">SonicSense AI</h1>', unsafe_allow_html=True)
st.markdown('<p class="subtitle">Next-Gen Audio Intelligence & Music Genre Insights</p>', unsafe_allow_html=True)

# 🏠 Page 1: Dashboard & Upload
if page == "🏠 Dashboard & Upload":
    st.markdown("## Upload Audio Track")
    st.write(
        "Upload a `.wav` file to perform audio processing, extract acoustic features, "
        "and generate explainable AI genre classifications."
    )
    
    col1, col2 = st.columns([2, 1])
    
    with col1:
        # File uploader
        uploaded_file = st.file_uploader("Choose a WAV file", type=["wav"])
        
        # Or load sample files
        st.markdown("### Or Try a Sample Track")
        sample_options = ["None"] + [f.name for f in config.SAMPLE_AUDIO_DIR.glob("*.wav")]
        selected_sample = st.selectbox("Select a sample track", sample_options)
        
        file_to_process = None
        temp_audio_path = None
        
        if uploaded_file is not None:
            # Save uploaded file to temp path
            temp_dir = config.OUTPUT_DIR / "temp_uploads"
            temp_dir.mkdir(parents=True, exist_ok=True)
            temp_audio_path = temp_dir / uploaded_file.name
            with open(temp_audio_path, "wb") as f:
                f.write(uploaded_file.getbuffer())
            file_to_process = temp_audio_path
            file_name_display = uploaded_file.name
        elif selected_sample != "None":
            file_to_process = config.SAMPLE_AUDIO_DIR / selected_sample
            file_name_display = selected_sample
            
        if file_to_process:
            st.markdown("#### Audio Player")
            st.audio(str(file_to_process), format="audio/wav")
            
            # Analyze button
            if st.button("Run Sonic Analysis", type="primary"):
                if not assets:
                    st.error("Cannot run classification. Model assets are not loaded.")
                else:
                    with st.spinner("Analyzing audio frequencies and running CNN inferences..."):
                        try:
                            # Run prediction pipeline
                            results = predict_genre(file_to_process)
                            
                            # Cache in session state
                            st.session_state.processed = True
                            st.session_state.audio_path = file_to_process
                            st.session_state.audio_name = file_name_display
                            st.session_state.prediction_results = results
                            
                            st.success("Sonic analysis complete! Navigate to other tabs to view visualizations and insights.")
                        except Exception as e:
                            st.error(f"Error during audio processing: {str(e)}")
                            
    with col2:
        st.markdown(
            """
            <div class="custom-card">
                <div class="card-header">AI Pipeline Architecture</div>
                <div style="font-size:0.9rem; line-height: 1.5; color:#cccccc;">
                    <b>1. Preprocessing Layer</b><br>
                    Resamples to 22,050Hz mono, normalizes peak volume, and formats signal to a standard 10-second window.<br><br>
                    <b>2. Feature Extraction</b><br>
                    Computes Log-Mel Spectrogram matrices and statistical means/variances of spectral centroid, ZCR, RMS, chroma, and tempo.<br><br>
                    <b>3. Deep Learning CNN</b><br>
                    Runs 2D Mel-Spectrogram matrix through Convolutional and MaxPooling networks for spatial pattern genre recognition.
                </div>
            </div>
            """,
            unsafe_allow_html=True
        )

# 📊 Page 2: Audio Visualizations
elif page == "📊 Audio Visualizations":
    if not st.session_state.processed:
        st.warning("⚠️ Please upload and analyze an audio file on the Dashboard page first.")
    else:
        st.markdown(f"## Audio Analysis & Visualizations")
        st.markdown(f"**Analyzing Track:** `{st.session_state.audio_name}`")
        
        results = st.session_state.prediction_results
        y = results["y_audio"]
        features = results["features"]
        
        # Display scalar feature cards
        col1, col2, col3, col4 = st.columns(4)
        with col1:
            st.markdown(
                f'<div class="custom-card"><div class="card-header">Tempo</div><div class="card-value">{features.get("tempo", 0.0):.1f} <span style="font-size:1rem;color:#888888;">BPM</span></div></div>',
                unsafe_allow_html=True
            )
        with col2:
            st.markdown(
                f'<div class="custom-card"><div class="card-header">Brightness</div><div class="card-value">{features.get("spectral_centroid_mean", 0.0):.0f} <span style="font-size:1rem;color:#888888;">Hz</span></div></div>',
                unsafe_allow_html=True
            )
        with col3:
            st.markdown(
                f'<div class="custom-card"><div class="card-header">RMS Energy</div><div class="card-value">{features.get("rms_mean", 0.0):.3f}</div></div>',
                unsafe_allow_html=True
            )
        with col4:
            st.markdown(
                f'<div class="custom-card"><div class="card-header">Noisiness (ZCR)</div><div class="card-value">{features.get("zcr_mean", 0.0):.3f}</div></div>',
                unsafe_allow_html=True
            )
            
        # Plotly charts
        st.markdown("### Waveform Envelope")
        fig_wave = plot_waveform(y, sr=config.SAMPLE_RATE, use_plotly=True)
        st.plotly_chart(fig_wave, use_container_width=True)
        
        col_left, col_right = st.columns(2)
        with col_left:
            st.markdown("### Mel Spectrogram (Frequency Intensity)")
            mel_spec = extract_mel_spectrogram(y, config.SAMPLE_RATE)
            fig_spec = plot_spectrogram(mel_spec, sr=config.SAMPLE_RATE, use_plotly=True)
            st.plotly_chart(fig_spec, use_container_width=True)
            
        with col_right:
            st.markdown("### MFCC Features (Timbral Texture)")
            from src.feature_extraction import extract_mfcc
            mfcc = extract_mfcc(y, config.SAMPLE_RATE)
            fig_mfcc = plot_mfcc(mfcc, sr=config.SAMPLE_RATE, use_plotly=True)
            st.plotly_chart(fig_mfcc, use_container_width=True)

# 🧠 Page 3: Genre Classifier & XAI
elif page == "🧠 Genre Classifier & XAI":
    if not st.session_state.processed:
        st.warning("⚠️ Please upload and analyze an audio file on the Dashboard page first.")
    else:
        st.markdown("## Deep Learning Classification")
        st.markdown(f"**Analyzing Track:** `{st.session_state.audio_name}`")
        
        results = st.session_state.prediction_results
        pred_genre = results["predicted_genre"]
        confidence = results["confidence"]
        top_3 = results["top_3"]
        features = results["features"]
        
        col1, col2 = st.columns([1, 1.2])
        
        with col1:
            # Highlight Predicted Genre
            st.markdown(
                f"""
                <div class="custom-card" style="border-left: 5px solid #1DB954;">
                    <div class="card-header">Primary Genre Classification</div>
                    <div style="font-size:2.8rem; font-weight:800; color:#1DB954; text-transform:uppercase;">
                        {pred_genre}
                    </div>
                    <div style="font-size:1.1rem; color:#cccccc; margin-top:5px;">
                        Confidence Score: <b>{confidence*100:.2f}%</b>
                    </div>
                </div>
                """,
                unsafe_allow_html=True
            )
            
            # Top 3 probability bar chart
            st.markdown("### Top 3 Predicted Classes")
            df_top3 = pd.DataFrame(top_3)
            df_top3["probability"] = df_top3["probability"] * 100
            
            fig_top3 = px.bar(
                df_top3,
                x="probability",
                y="genre",
                orientation="h",
                color="probability",
                color_continuous_scale=["#9b59b6", "#1DB954"],
                labels={"probability": "Probability (%)", "genre": "Genre"},
                template="plotly_dark",
                height=250
            )
            fig_top3.update_layout(showlegend=False, coloraxis_showscale=False)
            st.plotly_chart(fig_top3, use_container_width=True)
            
        with col2:
            # Radar chart comparison
            st.markdown("### Benchmark Profile Comparison")
            fig_radar = plot_genre_comparison(features, pred_genre, assets["genre_stats"], use_plotly=True)
            st.plotly_chart(fig_radar, use_container_width=True)
            
        st.markdown("---")
        
        # Explainable AI report block
        st.markdown("### Model Decision Attribution (Explainable AI)")
        explanation = generate_explanation(features, pred_genre, assets["genre_stats"])
        
        st.markdown(
            f"""
            <div style="background-color:rgba(26, 26, 26, 0.5); padding:25px; border-radius:12px; border: 1px solid rgba(255, 255, 255, 0.05); line-height:1.6;">
                {explanation['markdown_report']}
            </div>
            """,
            unsafe_allow_html=True
        )

# 🎶 Page 4: Recommender System
elif page == "🎶 Recommender System":
    if not st.session_state.processed:
        st.warning("⚠️ Please upload and analyze an audio file on the Dashboard page first.")
    else:
        st.markdown("## Acoustic Recommender System")
        st.markdown("Find tracks in the reference library that exhibit the closest structural, spectral, and temporal characteristics.")
        
        results = st.session_state.prediction_results
        features = results["features"]
        
        recommendations = recommend_similar_tracks(features, top_k=5)
        
        if not recommendations:
            st.info("No recommendation database found. Train the model to generate the reference library.")
        else:
            st.markdown("### Top Acoustically Similar Tracks")
            
            # Render as a nice table
            df_rec = pd.DataFrame(recommendations)
            df_rec.columns = ["Reference Filename", "Reference Genre", "Acoustic Similarity"]
            df_rec["Acoustic Similarity"] = df_rec["Acoustic Similarity"].map(lambda s: f"{s * 100:.1f}%")
            
            st.dataframe(df_rec, use_container_width=True, hide_index=True)
            
            # Display matching cards
            st.markdown("#### Similarity Visual Matches")
            cols = st.columns(len(recommendations))
            for i, rec in enumerate(recommendations):
                with cols[i]:
                    st.markdown(
                        f"""
                        <div class="custom-card" style="text-align:center;">
                            <div style="font-size:1.8rem;">💿</div>
                            <div style="font-size:0.8rem; font-weight:600; color:#888888; text-transform:uppercase;">Match #{i+1}</div>
                            <div style="font-size:1.1rem; font-weight:800; color:#1DB954; margin:5px 0;">{rec['genre']}</div>
                            <div style="font-size:0.75rem; color:#cccccc; overflow:hidden; text-overflow:ellipsis; white-space:nowrap; max-width:150px;" title="{rec['filename']}">{rec['filename']}</div>
                            <div style="font-size:0.9rem; font-weight:600; color:#9b59b6; margin-top:8px;">{rec['similarity']*100:.1f}% Similar</div>
                        </div>
                        """,
                        unsafe_allow_html=True
                    )

# 📥 Page 5: Export PDF Report
elif page == "📥 Export PDF Report":
    if not st.session_state.processed:
        st.warning("⚠️ Please upload and analyze an audio file on the Dashboard page first.")
    else:
        st.markdown("## Export Sonic Analysis PDF Report")
        st.write("Generate and download a comprehensive, styled PDF summary report containing all metrics, predictions, explainability statements, and static visualizations.")
        
        results = st.session_state.prediction_results
        
        # Button to trigger PDF building
        if st.button("Generate PDF Report", type="primary"):
            with st.spinner("Compiling ReportLab flowables and embedding static graphs..."):
                try:
                    # Generate explanation text
                    explanation = generate_explanation(
                        results["features"],
                        results["predicted_genre"],
                        assets["genre_stats"]
                    )
                    
                    # Generate PDF
                    pdf_path = generate_pdf_report(
                        filename=st.session_state.audio_name,
                        predicted_genre=results["predicted_genre"],
                        confidence=results["confidence"],
                        features=results["features"],
                        y_audio=results["y_audio"],
                        explanation_md=explanation["markdown_report"],
                        genre_stats=assets["genre_stats"]
                    )
                    
                    # Read bytes for downloader
                    with open(pdf_path, "rb") as f:
                        pdf_bytes = f.read()
                        
                    st.success("PDF Report generated successfully!")
                    
                    st.download_button(
                        label="Download PDF Report",
                        data=pdf_bytes,
                        file_name=pdf_path.name,
                        mime="application/pdf",
                    )
                except Exception as e:
                    st.error(f"Failed to generate PDF: {str(e)}")
