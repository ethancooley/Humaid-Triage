"""
FastAPI backend for the Disaster Tweet Triage Console.

Loads a fine-tuned DistilBERT model (either from a local directory or a
Hugging Face Hub model repo) plus its calibration temperature, and serves
both the static frontend and a /predict inference endpoint.

Model source is configured via environment variables:
  MODEL_SOURCE = "local" (default) or "hub"
  MODEL_PATH   = local directory (default: ./model_files) OR hub repo id
  TEMPERATURE  = calibration temperature (default: 1.115, from training)
"""
# AI Assistance Attribution:
#     Portions of this project were developed with the assistance of Claude (Anthropic).
#     https://claude.ai


import os
from pathlib import Path

import torch
import torch.nn.functional as F
from fastapi import FastAPI
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel
from transformers import AutoModelForSequenceClassification, AutoTokenizer

# Fixed HumAID category list (alphabetical, matching LabelEncoder's
# deterministic ordering during training) — see scripts/plot_confusion_matrix.py
# in the main repo for the same fallback list.
CLASS_NAMES = [
    "caution_and_advice",
    "displaced_people_and_evacuations",
    "infrastructure_and_utility_damage",
    "injured_or_dead_people",
    "missing_or_found_people",
    "not_humanitarian",
    "other_relevant_information",
    "requests_or_urgent_needs",
    "rescue_volunteering_or_donation_effort",
    "sympathy_and_support",
]

# Categories where a false negative carries outsized real-world cost —
# surfaced distinctly in the UI regardless of confidence.
HIGH_STAKES = {"injured_or_dead_people", "missing_or_found_people", "requests_or_urgent_needs"}

MODEL_SOURCE = os.environ.get("MODEL_SOURCE", "local")
MODEL_PATH = os.environ.get("MODEL_PATH", "./model_files")
TEMPERATURE = float(os.environ.get("TEMPERATURE", "1.115"))
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

app = FastAPI(title="HumAID Triage Console")

print(f"Loading model from {MODEL_SOURCE}:{MODEL_PATH} ...")
tokenizer = AutoTokenizer.from_pretrained(MODEL_PATH)
model = AutoModelForSequenceClassification.from_pretrained(MODEL_PATH).to(DEVICE)
model.eval()
print(f"Model loaded on {DEVICE}. Temperature: {TEMPERATURE}")


class PredictRequest(BaseModel):
    text: str


class PredictResponse(BaseModel):
    category: str
    confidence: float
    high_stakes: bool
    all_scores: dict[str, float]


@torch.no_grad()
def predict(text: str) -> PredictResponse:
    inputs = tokenizer(text, return_tensors="pt", truncation=True, max_length=128).to(DEVICE)
    logits = model(**inputs).logits
    probs = F.softmax(logits / TEMPERATURE, dim=1).cpu().numpy()[0]

    top_idx = int(probs.argmax())
    category = CLASS_NAMES[top_idx]
    all_scores = {CLASS_NAMES[i]: float(probs[i]) for i in range(len(CLASS_NAMES))}

    return PredictResponse(
        category=category,
        confidence=float(probs[top_idx]),
        high_stakes=category in HIGH_STAKES,
        all_scores=all_scores,
    )


@app.post("/predict", response_model=PredictResponse)
def predict_endpoint(req: PredictRequest):
    if not req.text.strip():
        return PredictResponse(category="", confidence=0.0, high_stakes=False, all_scores={})
    return predict(req.text)


@app.get("/")
def serve_index():
    return FileResponse(Path(__file__).parent / "static" / "index.html")


app.mount("/static", StaticFiles(directory=Path(__file__).parent / "static"), name="static")
