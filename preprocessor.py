# preprocessor.py
import re
from transformers import AutoTokenizer
from functools import lru_cache

class TextPreprocessor:
    def __init__(self, model_name="google/muril-base-cased"):
        # use_fast=True leverages Rust based tokenizer for maximum speed
        print("Initialising fast tokenizer...")
        self.tokenizer = AutoTokenizer.from_pretrained(model_name, use_fast=True)
        
    @lru_cache(maxsize=1000)
    def clean_text(self, text: str) -> str:
        """
        Cleans input string text before it hits tokenization.
        LRU Cache ensures exact identical messages are skipped dynamically.
        """
        if not text:
            return ""
        
        # Strip invisible chars and normalize spaces
        text = re.sub(r'\s+', ' ', text).strip()
        
        # Handle Devanagari normalizations if needed, simply stripping emojis here
        text = text.encode('ascii', 'ignore').decode('utf-8') if text.isascii() else text
        
        return text

    def tokenize_batch(self, texts: list):
        """
        Tokenizes smartly. Keep first 128 max length since scam signals (like urgent/OTP)
        heavily appear in the introductory context, saving GPU memory processing zero-padded tokens.
        """
        cleaned = [self.clean_text(t) for t in texts]
        inputs = self.tokenizer(
            cleaned, 
            padding=True, 
            truncation=True, 
            max_length=128, 
            return_tensors="pt"
        )
        inputs.pop("token_type_ids", None)
        return inputs
