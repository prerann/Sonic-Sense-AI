"""
Utilities module for SonicSense AI.
Provides file operations, logging configuration, and PDF report generation.
"""

import logging
import os
from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np

from reportlab.lib.pagesizes import letter
from reportlab.lib import colors
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Image, Table, TableStyle, PageBreak
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle

from src import config
from src.visualization import plot_waveform, plot_spectrogram, plot_genre_comparison
from src.feature_extraction import extract_mel_spectrogram

logger = logging.getLogger(__name__)

def generate_pdf_report(
    filename: str,
    predicted_genre: str,
    confidence: float,
    features: dict,
    y_audio: np.ndarray,
    explanation_md: str,
    genre_stats: dict
) -> Path:
    """
    Assembles a PDF report containing classification results, visualizations, 
    key audio features, and explanation text.
    
    Args:
        filename: Name of the uploaded file.
        predicted_genre: The classified genre.
        confidence: Prediction confidence (0.0 to 1.0).
        features: Extracted 1D features.
        y_audio: Preprocessed audio waveform.
        explanation_md: Explainability report text.
        genre_stats: Database of class feature averages.
        
    Returns:
        Path to the generated PDF.
    """
    output_pdf_path = config.OUTPUT_DIR / f"SonicSense_Report_{Path(filename).stem}.pdf"
    logger.info(f"Generating PDF report: {output_pdf_path}")
    
    # 1. Generate and save temporary static plots to merge into PDF
    temp_plots = []
    
    try:
        # Create temp filenames
        waveform_temp = config.OUTPUT_DIR / "temp_waveform.png"
        spectrogram_temp = config.OUTPUT_DIR / "temp_spectrogram.png"
        comparison_temp = config.OUTPUT_DIR / "temp_comparison.png"
        
        # Waveform Plot
        fig_wave = plot_waveform(y_audio, use_plotly=False)
        fig_wave.savefig(waveform_temp, dpi=150, bbox_inches="tight", facecolor="#121212")
        plt.close(fig_wave)
        temp_plots.append(waveform_temp)
        
        # Spectrogram Plot
        mel_spec = extract_mel_spectrogram(y_audio, config.SAMPLE_RATE)
        fig_spec = plot_spectrogram(mel_spec, use_plotly=False)
        fig_spec.savefig(spectrogram_temp, dpi=150, bbox_inches="tight", facecolor="#121212")
        plt.close(fig_spec)
        temp_plots.append(spectrogram_temp)
        
        # Comparison Plot
        fig_comp = plot_genre_comparison(features, predicted_genre, genre_stats, use_plotly=False)
        fig_comp.savefig(comparison_temp, dpi=150, bbox_inches="tight", facecolor="#121212")
        plt.close(fig_comp)
        temp_plots.append(comparison_temp)
        
    except Exception as e:
        logger.error(f"Error generating static figures for PDF: {str(e)}")
        # Clean up already created temp plots if possible
        for path in temp_plots:
            if path.exists():
                os.remove(path)
        raise RuntimeError(f"Static figure generation failed: {str(e)}")
        
    # 2. Build the ReportLab PDF Document
    try:
        doc = SimpleDocTemplate(
            str(output_pdf_path),
            pagesize=letter,
            rightMargin=40, leftMargin=40, topMargin=40, bottomMargin=40
        )
        
        styles = getSampleStyleSheet()
        
        # Define custom professional styles
        title_style = ParagraphStyle(
            name="TitleStyle",
            parent=styles["Heading1"],
            fontSize=24,
            textColor=colors.HexColor("#1DB954"),  # SonicSense green
            spaceAfter=15,
            alignment=1  # Centered
        )
        
        subtitle_style = ParagraphStyle(
            name="SubTitleStyle",
            parent=styles["Normal"],
            fontSize=10,
            textColor=colors.HexColor("#888888"),
            alignment=1,
            spaceAfter=25
        )
        
        section_heading = ParagraphStyle(
            name="SectionHeading",
            parent=styles["Heading2"],
            fontSize=14,
            textColor=colors.HexColor("#2c3e50"),
            spaceBefore=12,
            spaceAfter=8,
            borderPadding=2
        )
        
        body_style = ParagraphStyle(
            name="ReportBody",
            parent=styles["BodyText"],
            fontSize=9.5,
            leading=14,
            textColor=colors.HexColor("#2c3e50")
        )
        
        code_style = ParagraphStyle(
            name="ReportCode",
            parent=styles["Code"],
            fontSize=9,
            leading=12,
            textColor=colors.HexColor("#1abc9c"),
            backColor=colors.HexColor("#f8f9fa"),
            borderPadding=4
        )
        
        story = []
        
        # Header / Title Block
        story.append(Paragraph("SonicSense AI", title_style))
        story.append(Paragraph("Audio Intelligence & Music Genre Analysis Report", subtitle_style))
        
        # Metadata Block
        meta_data = [
            [Paragraph("<b>File Analyzed:</b>", body_style), Paragraph(filename, body_style)],
            [Paragraph("<b>Classification Result:</b>", body_style), Paragraph(f"<b>{predicted_genre.upper()}</b>", body_style)],
            [Paragraph("<b>Prediction Confidence:</b>", body_style), Paragraph(f"{confidence*100:.2f}%", body_style)],
            [Paragraph("<b>Sampling Rate:</b>", body_style), Paragraph(f"{config.SAMPLE_RATE} Hz", body_style)]
        ]
        
        t_meta = Table(meta_data, colWidths=[150, 350])
        t_meta.setStyle(TableStyle([
            ("BACKGROUND", (0, 0), (-1, -1), colors.HexColor("#fcfcfc")),
            ("ALIGN", (0, 0), (-1, -1), "LEFT"),
            ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
            ("TOPPADDING", (0, 0), (-1, -1), 4),
            ("BOX", (0, 0), (-1, -1), 1, colors.HexColor("#1DB954")),
            ("INNERGRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#e0e0e0")),
        ]))
        story.append(t_meta)
        story.append(Spacer(1, 15))
        
        # Key Audio Features Block
        story.append(Paragraph("Acoustic Feature Profiles", section_heading))
        
        feature_data = [
            [Paragraph("<b>Feature Attribute</b>", body_style), Paragraph("<b>Value</b>", body_style), Paragraph("<b>Description</b>", body_style)],
            [Paragraph("Tempo (BPM)", body_style), Paragraph(f"{features.get('tempo', 0.0):.1f}", body_style), Paragraph("Calculated beats per minute rhythm pacing.", body_style)],
            [Paragraph("Acoustic Brightness", body_style), Paragraph(f"{features.get('spectral_centroid_mean', 0.0):.1f} Hz", body_style), Paragraph("Spectral centroid indicating high-frequency energy.", body_style)],
            [Paragraph("Audio Intensity (RMS)", body_style), Paragraph(f"{features.get('rms_mean', 0.0):.3f}", body_style), Paragraph("Average Root-Mean-Square amplitude (volume).", body_style)],
            [Paragraph("Noisiness (ZCR)", body_style), Paragraph(f"{features.get('zcr_mean', 0.0):.3f}", body_style), Paragraph("Rate at which signal changes sign (transients).", body_style)]
        ]
        t_feat = Table(feature_data, colWidths=[130, 90, 280])
        t_feat.setStyle(TableStyle([
            ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#2c3e50")),
            ("TEXTCOLOR", (0, 0), (-1, 0), colors.whitesmoke),
            ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
            ("TOPPADDING", (0, 0), (-1, -1), 4),
            ("GRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#e0e0e0")),
        ]))
        # Clean text styling for the table headers
        for col in range(3):
            feature_data[0][col].style.textColor = colors.whitesmoke
            
        story.append(t_feat)
        story.append(Spacer(1, 15))
        
        # Embed Visualizations
        story.append(Paragraph("Waveform & Spectral Visualizations", section_heading))
        
        # Waveform Image
        img_wave = Image(str(waveform_temp), width=500, height=180)
        story.append(img_wave)
        story.append(Spacer(1, 10))
        
        # PageBreak to prevent overflow issues
        story.append(PageBreak())
        
        # Spectrogram Image
        story.append(Paragraph("Mel Spectrogram Analysis", section_heading))
        img_spec = Image(str(spectrogram_temp), width=500, height=220)
        story.append(img_spec)
        story.append(Spacer(1, 15))
        
        # Feature comparison Image
        story.append(Paragraph("Genre Benchmark Profiling", section_heading))
        img_comp = Image(str(comparison_temp), width=450, height=240)
        story.append(img_comp)
        story.append(Spacer(1, 15))
        
        story.append(PageBreak())
        
        # Explainable AI Insights Section
        story.append(Paragraph("Explainable AI Insights & Decision Attribution", section_heading))
        
        # Format the explanation text beautifully (convert basic markdown syntax to simple reportlab tags)
        # Alternate bold tags correctly
        parts = explanation_md.split("**")
        html_parts = []
        for i, part in enumerate(parts):
            if i % 2 == 1:
                html_parts.append(f"<b>{part}</b>")
            else:
                html_parts.append(part)
        html_text = "".join(html_parts)
        
        # Format line-by-line elements (headers, lists)
        lines = html_text.split("\n")
        for line in lines:
            if line.strip():
                para_text = line.strip()
                if para_text.startswith("### "):
                    para_text = f"<b>{para_text[4:]}</b>"
                elif para_text.startswith("#### "):
                    para_text = f"<b>{para_text[5:]}</b>"
                elif para_text.startswith("  - "):
                    para_text = f"&nbsp;&nbsp;&nbsp;&nbsp;&bull; {para_text[4:]}"
                elif para_text.startswith("- "):
                    para_text = f"&bull; {para_text[2:]}"
                
                # Replace backticks with quotes
                para_text = para_text.replace("`", "'")
                
                story.append(Paragraph(para_text, body_style))
                story.append(Spacer(1, 6))

                
        # Build Document
        doc.build(story)
        logger.info(f"Successfully generated PDF report at {output_pdf_path}")
        
    except Exception as e:
        logger.error(f"Error compiling PDF: {str(e)}")
        raise RuntimeError(f"PDF creation failed: {str(e)}")
        
    finally:
        # Clean up temporary saved plot files
        for path in temp_plots:
            if path.exists():
                try:
                    os.remove(path)
                except Exception as ex:
                    logger.warning(f"Could not remove temporary file {path}: {str(ex)}")
                    
    return output_pdf_path
