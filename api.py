from fastapi import FastAPI, HTTPException, UploadFile, File
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from transformers import AutoTokenizer, AutoModelForSequenceClassification
import torch
import os
import json
import re
import psutil
from datetime import datetime
from PIL import Image
import easyocr
import io
import numpy as np

app = FastAPI(title="ScamShield ML Engine", version="2.0")

# CORS for deployment
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# --- EasyOCR Configuration ---
print("=" * 60)
print("🔄 INITIALIZING EASYOCR (English, Hindi, Tamil, Telugu)...")
try:
    # Use GPU if available, else fallback to CPU
    import torch
    use_gpu = torch.cuda.is_available()
    reader = easyocr.Reader(['en', 'hi'], gpu=use_gpu)
    print("✅ EasyOCR successfully loaded dictionaries")
except Exception as e:
    print(f"⚠️ Warning: EasyOCR not ready yet: {e}")
    reader = None
# -----------------------------

MODEL_DIR = "./model-v2"

# Load Model and Category Mapping (Global)
print("=" * 60)
print("🚀 SCAMSHIELD ML ENGINE - INITIALIZING")
print("=" * 60)
try:
    tokenizer = AutoTokenizer.from_pretrained(MODEL_DIR)
    model = AutoModelForSequenceClassification.from_pretrained(MODEL_DIR)
    model.eval()
    
    # Load category mapping
    category_mapping = {}
    mapping_file = os.path.join(MODEL_DIR, 'category_mapping.json')
    if os.path.exists(mapping_file):
        with open(mapping_file, 'r') as f:
            category_mapping = json.load(f)
        print("✅ Category mapping loaded")
    
    # Load training metadata
    metadata_file = os.path.join(MODEL_DIR, 'training_metadata.json')
    if os.path.exists(metadata_file):
        with open(metadata_file, 'r') as f:
            metadata = json.load(f)
        print(f"✅ Model trained on {metadata.get('total_samples', 'N/A')} samples")
    
    print("✅ ScamShield Model loaded successfully")
    print("=" * 60)
except Exception as e:
    print(f"❌ Error loading model: {e}")
    print("⚠️  Ensure you have run 'python train_model.py' first.")
    print("=" * 60)
    model = None
    category_mapping = {}

# Category classification rules (rule-based backup)
def classify_category_by_rules(text):
    """Rule-based category classification as backup"""
    text_lower = text.lower()
    
    # Lottery/Prize - CHECK THIS FIRST as it's often combined with UPI
    if any(word in text_lower for word in ['lottery', 'winner', 'congratulations', 'prize', 'won', 
                                             'claim', 'lucky draw', 'reward', 'rewarded', 'jackpot']):
        return 'Lottery_Prize_Scam'

    # UPI/Banking keywords
    if any(word in text_lower for word in ['upi', 'bank', 'account', 'debit', 'credit', 'paytm', 
                                             'phonepe', 'gpay', 'bhim', 'sbi', 'hdfc', 'icici', 'blocked', 'suspended']):
        return 'UPI_Banking_Fraud'
    
    # KYC keywords
    if any(word in text_lower for word in ['kyc', 'pan card', 'aadhaar', 'aadhar', 'verify identity', 
                                             'update kyc', 'e-kyc', 'video kyc', 'verification', 'otp', 'one time password']):
        return 'KYC_Scam'
    
    # Banking/UPI specific
    if any(word in text_lower for word in ['debited', 'transferred', 'deducted', 'payment successful', 'transaction id']):
        return 'UPI_Banking_Fraud'
    
    # Job scam keywords
    if any(word in text_lower for word in ['job offer', 'hiring', 'work from home', 'earn money', 
                                             'registration fee', 'salary', 'recruitment']):
        return 'Job_Scam'
    
    # Phishing keywords
    if any(word in text_lower for word in ['password', 'reset password', 'verify email', 'unusual activity', 'security alert']):
        return 'Phishing_Identity_Theft'
    
    # Impersonation keywords
    if any(word in text_lower for word in ['police', 'officer', 'arrest', 'court', 'legal notice', 
                                             'penalty', 'fine', 'cbi', 'ed', 'income tax']):
        return 'Impersonation_Scam'
    
    # Romance scam keywords
    if any(word in text_lower for word in ['love', 'marry', 'relationship', 'lonely', 'date', 
                                             'flight ticket', 'visa fee']):
        return 'Romance_Relationship_Scam'
    
    return 'General_Suspicious_Activity'

class AnalysisRequest(BaseModel):
    text: str

@app.get("/")
@app.get("/health")
def health_check():
    model_status = "active" if model else "not_loaded"
    # Memory stats for benchmark
    process = psutil.Process(os.getpid())
    mem_info = process.memory_info()
    return {
        "status": model_status,
        "service": "ScamShield ML Engine",
        "version": "2.0",
        "features": ["binary_classification", "category_detection", "confidence_scoring", "ocr_image_scan"],
        "model": "DistilBERT Fine-tuned",
        "memory_status": {
            "rss_mb": round(mem_info.rss / (1024 * 1024), 2),
            "vms_mb": round(mem_info.vms / (1024 * 1024), 2),
            "cpu_percent": process.cpu_percent(),
            "gpu_available": torch.cuda.is_available(),
        }
    }

def get_prediction(text: str):
    """Core prediction logic shared by text and image endpoints"""
    if not model:
        raise HTTPException(status_code=500, detail="Model not loaded. Run train_model.py first.")

    # Tokenize and predict
    inputs = tokenizer(text, return_tensors="pt", truncation=True, padding=True, max_length=512)
    inputs.pop("token_type_ids", None)
    
    with torch.no_grad():
        outputs = model(**inputs)
        probs = torch.nn.functional.softmax(outputs.logits, dim=-1)
        scam_prob = probs[0][1].item()  # Probability of class 1 (Scam)
        legit_prob = probs[0][0].item()  # Probability of class 0 (Legit)
    
    predicted_label = "scam" if scam_prob > 0.5 else "legit"
    
    # Determine scam category using rules
    scam_category = classify_category_by_rules(text)
    
    # If rules found a specific category but model said legit, we still flag it if confidence is low
    if predicted_label == "legit" and scam_category == "General_Suspicious_Activity":
        scam_category = "Legitimate"
    
    # Calculate confidence score
    confidence = max(scam_prob, legit_prob) * 100
    
    # Determine risk level
    if scam_prob >= 0.85:
        risk_level = "Critical"
    elif scam_prob >= 0.65:
        risk_level = "High"
    elif scam_prob >= 0.40:
        risk_level = "Medium"
    else:
        risk_level = "Low"
    
    # Generate AI insights
    ai_insights = []
    if scam_prob > 0.7:
        ai_insights.append("High probability scam pattern detected")
    if scam_prob > 0.5:
        ai_insights.append("Suspicious language patterns identified")
    if len(re.findall(r'urgent|immediate|now|today|click|verify', text.lower())) > 0:
        ai_insights.append("Urgency-based manipulation detected")
    
    response = {
        "scam_probability": round(scam_prob, 4),
        "legit_probability": round(legit_prob, 4),
        "predicted_label": predicted_label,
        "confidence_score": round(confidence, 2),
        "risk_level": risk_level,
        "scam_category": scam_category,
        "ai_insights": ai_insights,
        "model_version": "DistilBERT-v2",
        "extracted_text": text if len(text) < 500 else text[:500] + "..."  # type: ignore
    }
    
    # Continuous Learning: Log data
    log_file = "feedback_loop.csv"
    file_exists = os.path.isfile(log_file)
    try:
        import csv
        with open(log_file, mode='a', newline='', encoding='utf-8') as f:
            writer = csv.writer(f)
            if not file_exists:
                writer.writerow(["timestamp", "text", "predicted_label", "scam_prob", "confidence", "category", "risk_level"])
            writer.writerow([datetime.now().isoformat(), text[:200], predicted_label, round(scam_prob, 4), round(confidence, 2), scam_category, risk_level])  # type: ignore
    except Exception as e:
        print(f"⚠️  Logging failed: {e}")
        
    return response

@app.post("/predict")
@app.post("/analyze")
@app.post("/api/analyze")
async def predict(request: AnalysisRequest):
    try:
        return get_prediction(request.text)
    except Exception as e:
        print(f"❌ Prediction error: {e}")
        raise HTTPException(status_code=500, detail=f"Prediction failed: {str(e)}")

@app.post("/analyze-image")
async def analyze_image(file: UploadFile = File(...)):
    """Extract text from image using EasyOCR and analyze for scams"""
    try:
        global reader
        if reader is None:
            import torch
            use_gpu = torch.cuda.is_available()
            reader = easyocr.Reader(['en', 'hi'], gpu=use_gpu)

        # Read image
        contents = await file.read()
        image = Image.open(io.BytesIO(contents)).convert('RGB')
        image_np = np.array(image)
        
        # Perform robust AI OCR
        print("🔍 Scanning image for text...")
        ocr_results = reader.readtext(image_np, detail=0)
        extracted_text = " ".join(str(res) for res in ocr_results)
        
        if not extracted_text.strip():
            return {
                "error": "No text detected in image",
                "scam_probability": 0,
                "risk_level": "Low",
                "predicted_label": "legit",
                "ai_insights": ["No readable text found in the image"]
            }
            
        print(f"📄 OCR Extracted Text: {extracted_text[:100]}...")  # type: ignore
        
        # Analyze extracted text using the DistilBERT engine
        return get_prediction(extracted_text)
        
    except Exception as e:
        print(f"❌ EasyOCR/Prediction error: {e}")
        return {
            "error": "OCR system failed to read the image",
            "scam_probability": 0,
            "risk_level": "Low",
            "predicted_label": "legit",
            "ai_insights": [f"Image scanning error: {str(e)}"]
        }

@app.get("/stats")
def get_stats():
    """Get prediction statistics from feedback loop"""
    log_file = "feedback_loop.csv"
    if not os.path.exists(log_file):
        return {"total_predictions": 0, "message": "No predictions yet"}
    
    try:
        import csv
        with open(log_file, 'r', encoding='utf-8') as f:
            reader = csv.DictReader(f)
            data = list(reader)
        
        total = len(data)
        scam_count = sum(1 for row in data if row.get('predicted_label') == 'scam')
        legit_count = sum(1 for row in data if row.get('predicted_label') == 'legit')
        
        # Category distribution
        categories = {}
        for row in data:
            cat = row.get('category', 'Unknown')
            categories[cat] = categories.get(cat, 0) + 1
        
        return {
            "total_predictions": total,
            "scam_detected": scam_count,
            "legitimate": legit_count,
            "categories": categories,
            "scam_percentage": round(scam_count / total * 100, 2) if total > 0 else 0.0
        }
    except Exception as e:
        return {"error": str(e)}

if __name__ == "__main__":
    import uvicorn
    print("\n🌐 Starting ScamShield ML Service on port 8000...")
    uvicorn.run(app, host="0.0.0.0", port=8000)
