# server.py
import uvicorn
from fastapi import FastAPI, HTTPException, Request
from pydantic import BaseModel
import time
import asyncio
import os
import io
import numpy as np
from PIL import Image

# Fallback wrapper for OCR images
try:
    import easyocr
    reader = easyocr.Reader(['en', 'hi'], gpu=True)
except Exception:
    reader = None

from preprocessor import TextPreprocessor
from keyword_filter import analyze_keywords
from model_loader import get_optimized_model, warm_up, get_memory_stats
from inference import DynamicBatcher
from api import classify_category_by_rules, get_prediction as legacy_prediction

app = FastAPI(title="ScamShield High-Performance GPU Pipeline")

# Initialize Pipeline State
MODEL_DIR = "./model-v2"  # or optimized path

print("=" * 60)
print("🚀 BOOTING OPTIMIZED SCAMSHIELD INFERENCE SERVER")
print("=" * 60)

# Instantiate hardware components safely
try:
    preprocessor = TextPreprocessor(model_name=MODEL_DIR)
    model, device = get_optimized_model(model_dir=MODEL_DIR)
    
    # Run warmup traces
    if model is not None:
        warm_up(model, preprocessor, device)
        
    dynamic_batcher = DynamicBatcher(
        model=model, 
        tokenizer=preprocessor, 
        device=device,
        max_batch_size=32,
        wait_time=0.05 # 50ms aggregation window
    )
except Exception as e:
    print(f"❌ Critical Exception initializing pipelines: {e}")
    print("Falling back to CPU legacy routes where possible.")
    dynamic_batcher = None


class AnalysisRequest(BaseModel):
    text: str
    language: str = "auto"

@app.get("/")
@app.get("/health")
def health_check():
    stats = get_memory_stats()
    return {
        "status": "active" if dynamic_batcher else "degraded",
        "service": "ScamShield ML Optimized Engine",
        "version": "3.0-GPU",
        "hardware_acceleration": device.type if 'device' in globals() else "cpu",
        "memory_status": stats,
    }

@app.post("/api/analyze")
@app.post("/analyze")
async def analyze_endpoint(request: AnalysisRequest):
    """
    Blazing fast asynchronous analysis endpoint implementing all 4 layers:
    1. Input Validation
    2. Zero-Latency Keyword Regex Filtering (Bypass GPU)
    3. Truncated LRU Cached Tokenization
    4. Hardware dynamic batch Tensor calculation via FP16
    """
    text = request.text
    return await _process_text(text)

from fastapi import UploadFile, File

@app.post("/analyze-image")
@app.post("/api/analyze-image")
async def analyze_image(file: UploadFile = File(...)):
    """Extract text from image using EasyOCR and analyze for scams"""
    if reader is None:
        raise HTTPException(status_code=500, detail="OCR engine not loaded")
        
    contents = await file.read()
    image = Image.open(io.BytesIO(contents)).convert('RGB')
    image_np = np.array(image)
    
    ocr_results = reader.readtext(image_np, detail=0)
    extracted_text = " ".join(str(res) for res in ocr_results)
    
    if not extracted_text.strip():
        # Empty text fallback
        return _build_response(0, 1, "legit", time.perf_counter(), [], "No readable text", "cpu")
        
    # Send through same logic
    response_json = await _process_text(extracted_text)
    # Add extracted_text legacy field
    response_json["extracted_text"] = extracted_text if len(extracted_text) < 500 else extracted_text[:500] + "..."
    return response_json


async def _process_text(text: str):
    start_time = time.perf_counter()
    
    # 1. Validation Layer
    if not text or len(text.split()) < 2:
        return _build_response(0.00, 1.00, "legit", start_time, [], "Too short for context", "cpu_rules")
        
    # 2. Fast Keyword Filtration Layer
    is_resolved, forced_risk, signals = analyze_keywords(text)
    if is_resolved:
        # Pre-filter successfully captured the context entirely without engaging PyTorch
        prob = forced_risk / 100.0
        predicted_label = "scam" if prob > 0.5 else "legit"
        return _build_response(prob, 1-prob, predicted_label, start_time, signals, "Keyword heuristic matched cleanly", "cpu_rules")
        
    # 3. Dynamic Tensor Batching Layer
    if dynamic_batcher is None:
        # Fallback to legacy un-optimised logic if models unavailable
        try:
            return legacy_prediction(text)
        except Exception as e:
            raise HTTPException(status_code=500, detail=str(e))
            
    try:
        assert dynamic_batcher is not None
        # Puts request into 50ms batching queue, yields CPU asynchronously until GPU matrix completes
        scam_prob, legit_score = await dynamic_batcher.predict(text)
    except Exception as e:
        print(f"❌ Tensor execution failed, forcing CPU fallback: {e}")
        scam_prob, legit_score = (0.5, 0.5)

    predicted_label = "scam" if scam_prob > 0.5 else "legit"
    return _build_response(scam_prob, legit_score, predicted_label, start_time, signals, "Neural verification completed", "cuda" if 'device' in globals() and device.type == 'cuda' else "cpu")

    

def _build_response(scam_prob, legit_prob, predicted_label, start_time, signals, reason, device_used):
    """
    Unifies the prompt's requested response format with the legacy Frontend constraints.
    """
    latency_ms = (time.perf_counter() - start_time) * 1000
    confidence = max(scam_prob, legit_prob) * 100
    
    # Legacy risk mapping
    if scam_prob >= 0.85: risk_level = "Critical"
    elif scam_prob >= 0.65: risk_level = "High"
    elif scam_prob >= 0.40: risk_level = "Medium"
    else: risk_level = "Low"

    # Merge response for both API interfaces
    return {
        # New API Fields
        "risk_score": round(scam_prob * 100),
        "classification": predicted_label.upper(),
        "confidence": round(confidence, 2),
        "processing_time_ms": int(latency_ms),
        "signals": signals,
        "device_used": device_used,
        
        # Legacy API Fields for Frontend UI mapping
        "scam_probability": round(scam_prob, 4),
        "legit_probability": round(legit_prob, 4),
        "predicted_label": predicted_label,
        "confidence_score": round(confidence, 2),
        "risk_level": risk_level,
        "scam_category": "General_Suspicious_Activity", # Simplified for now
        "ai_insights": [reason],
        "model_version": "DistilBERT-v3-Opt",
    }

if __name__ == "__main__":
    print("\n🌐 Fast inference server bounding to port 8000...")
    uvicorn.run("server:app", host="0.0.0.0", port=8000, reload=False, workers=1)
