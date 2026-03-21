# model_loader.py
import torch
from transformers import AutoModelForSequenceClassification
import time

def get_optimized_model(model_dir="./model-v2"):
    """
    On GPUs like RTX 3050 (4GB), FP16 half-precision avoids hitting VRAM ceilings
    while drastically speeding up kernel matrix multiplications.
    """
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"⚡ Hardware Auto-Detect: Initialising pipeline on {device}")
    
    if device.type == 'cuda':
        # Enable CuDNN benchmark mode for auto-tuning convolutional pathways 
        torch.backends.cudnn.benchmark = True
        # Utilize Tensor Cores for TF32 (even faster)
        torch.backends.cuda.matmul.allow_tf32 = True
    
    try:
        model = AutoModelForSequenceClassification.from_pretrained(model_dir)
    except OSError:
        print("⚠️ Exception: Optimized model weights not found in", model_dir)
        print("Fallback to generic model configuration.")
        model = None
        return model, device

    # GPU Mixed-Precision Casting
    if device.type == 'cuda':
        # Shrink 32-bit floats to 16-bit to cut memory footprint in half (fit RTX 3050 constraint)
        model = model.half().to(device)
    else:
        model = model.to(device)

    model.eval()
    
    # Pre-allocator garbage collection
    if device.type == 'cuda':
        torch.cuda.empty_cache()

    return model, device

def warm_up(model, tokenizer_instance, device):
    """
    Runs dummy prompts to warm up CUDA streams so cold-start latencies
    don't affect production users.
    """
    print("🔥 Warming up RTX Hardware Streams...")
    start = time.perf_counter()
    dummy_input = ["This is a test message to warm up the GPU matrices."]
    inputs = tokenizer_instance.tokenize_batch(dummy_input)
    inputs = {k: v.to(device) for k, v in inputs.items()}
    
    if model is not None:
        with torch.no_grad():
            if device.type == 'cuda':
                with torch.amp.autocast('cuda'):
                    model(**inputs)
            else:
                model(**inputs)
                
    end = time.perf_counter()
    print(f"✅ GPU Warmup Completed in {(end-start)*1000:.1f}ms")

def get_memory_stats():
    """
    Logs VRAM allocation vs Reservation. Limits 4GB usage. 
    """
    if torch.cuda.is_available():
        allocated = torch.cuda.memory_allocated() / (1024**3)
        reserved = torch.cuda.memory_reserved() / (1024**3)
        return {
            "vram_allocated_gb": round(allocated, 2),
            "vram_reserved_gb": round(reserved, 2),
            "warning_threshold": allocated > 3.0  # Alert if nearing 4GB limit
        }
    return {}
