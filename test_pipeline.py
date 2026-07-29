"""
Verification test script for SonicSense AI.
Runs an end-to-end integration check of loading preprocessors, running predictions, 
generating explanation cards, executing Recommendations, and exporting PDF documents.
"""

import sys
from pathlib import Path

# Fix Windows console encoding for emoji printing
if sys.platform.startswith("win"):
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except AttributeError:
        pass

# Ensure project root is in python path
sys.path.append(str(Path(__file__).resolve().parent))


from src import config
from src.predict import predict_genre, load_prediction_assets
from src.explainability import generate_explanation
from src.recommendation import recommend_similar_tracks
from src.utils import generate_pdf_report

def main():
    print("====================================================")
    print("SonicSense AI: End-to-End Pipeline Integration Test")
    print("====================================================")
    
    # 1. Check if model files exist
    print("\n[Step 1/5] Checking model files...")
    if not config.MODEL_PATH.exists():
        print(f"ERROR: Model file not found at {config.MODEL_PATH}.")
        sys.exit(1)
    print("✅ Model files present.")
    
    # 2. Test Audio Prediction
    print("\n[Step 2/5] Running Prediction Pipeline...")
    sample_files = list(config.SAMPLE_AUDIO_DIR.glob("*.wav"))
    if not sample_files:
        print("ERROR: No sample files found in sample_audio/ directory.")
        sys.exit(1)
        
    test_file = sample_files[0]
    print(f"Testing on file: {test_file.name}")
    
    results = predict_genre(test_file)
    print(f"✅ Prediction completed:")
    print(f"   - Predicted Genre: {results['predicted_genre'].upper()}")
    print(f"   - Confidence Score: {results['confidence'] * 100:.2f}%")
    print("   - Top 3 Probabilities:")
    for idx, item in enumerate(results["top_3"]):
        print(f"     {idx+1}. {item['genre']}: {item['probability']*100:.1f}%")
        
    # 3. Test Explainability
    print("\n[Step 3/5] Generating Explainable AI Insights...")
    assets = load_prediction_assets()
    explanation = generate_explanation(results["features"], results["predicted_genre"], assets["genre_stats"])
    print("✅ Explainability report generated successfully.")
    print(f"   Summary: {explanation['summary']}")
    
    # 4. Test Recommendations
    print("\n[Step 4/5] Executing Acoustic Recommendations...")
    recs = recommend_similar_tracks(results["features"], top_k=3)
    print("✅ Recommendation query completed. Top recommendations:")
    for idx, rec in enumerate(recs):
        print(f"     - Rec #{idx+1}: {rec['filename']} ({rec['genre']}) - Similarity: {rec['similarity']*100:.1f}%")
        
    # 5. Test PDF Report Generation
    print("\n[Step 5/5] Generating PDF Report...")
    pdf_path = generate_pdf_report(
        filename=test_file.name,
        predicted_genre=results["predicted_genre"],
        confidence=results["confidence"],
        features=results["features"],
        y_audio=results["y_audio"],
        explanation_md=explanation["markdown_report"],
        genre_stats=assets["genre_stats"]
    )
    if pdf_path.exists():
        print(f"✅ PDF successfully generated at: {pdf_path}")
    else:
        print(f"ERROR: PDF file not found at {pdf_path}")
        sys.exit(1)
        
    print("\n🎉 ALL PIPELINE INTEGRATION TESTS COMPLETED SUCCESSFULLY! 🎉")

if __name__ == "__main__":
    main()
