"""
eval_model.py — Run this in the scam-shield-ml repo to get real, reportable metrics.

Usage:
    python eval_model.py

Requirements: same environment used for train_model.py (torch, transformers, sklearn, pandas)
If you don't have a saved model in ./model yet, run train_model.py first.
"""

import pandas as pd
import torch
from transformers import DistilBertTokenizer, DistilBertForSequenceClassification
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, f1_score, precision_score, recall_score, accuracy_score, confusion_matrix
import json
import os

# Import the same dataset used in train_model.py so the eval split matches exactly.
# Simplest approach: paste the same `data` dict from train_model.py here, or import it directly:
from train_model import data, category_mapping  # noqa: uses your existing training data

df = pd.DataFrame(data)
model_dir = "./model"

if not os.path.exists(model_dir):
    raise SystemExit("No trained model found in ./model — run train_model.py first.")

# Recreate the exact same split used during training (same random_state + stratify)
train_texts, val_texts, train_labels, val_labels = train_test_split(
    df['text'].tolist(),
    df['label'].tolist(),
    test_size=0.15,
    random_state=42,
    stratify=df['label'].tolist()
)

print(f"Evaluating on {len(val_texts)} held-out validation samples...")

tokenizer = DistilBertTokenizer.from_pretrained(model_dir)
model = DistilBertForSequenceClassification.from_pretrained(model_dir)
model.eval()

preds = []
with torch.no_grad():
    for text in val_texts:
        inputs = tokenizer(text, truncation=True, padding=True, max_length=512, return_tensors="pt")
        logits = model(**inputs).logits
        pred = torch.argmax(logits, dim=-1).item()
        preds.append(pred)

acc = accuracy_score(val_labels, preds)
f1 = f1_score(val_labels, preds)
precision = precision_score(val_labels, preds)
recall = recall_score(val_labels, preds)
cm = confusion_matrix(val_labels, preds)

print("\n" + "=" * 50)
print("REAL EVALUATION RESULTS (held-out validation set)")
print("=" * 50)
print(f"Accuracy:  {acc:.4f}")
print(f"Precision: {precision:.4f}")
print(f"Recall:    {recall:.4f}")
print(f"F1 Score:  {f1:.4f}")
print("\nConfusion Matrix (rows=actual, cols=predicted):")
print(cm)
print("\nFull classification report:")
print(classification_report(val_labels, preds, target_names=["Legitimate", "Scam"]))

# Save results so you can cite them / paste into README
results = {
    "accuracy": round(acc, 4),
    "precision": round(precision, 4),
    "recall": round(recall, 4),
    "f1_score": round(f1, 4),
    "val_samples": len(val_texts),
    "confusion_matrix": cm.tolist()
}
with open("eval_results.json", "w") as f:
    json.dump(results, f, indent=2)
print("\nSaved to eval_results.json — use these numbers, and only these, in your application.")
