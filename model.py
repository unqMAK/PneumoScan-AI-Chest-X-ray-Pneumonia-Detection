"""
Pneumonia Classification - Model Inference Module
Uses DenseNet-121 v3 for pneumonia detection + MobileNetV2 guardrail for lung validation.
Runs on CPU only - no GPU required.
"""
import os
import numpy as np
from io import BytesIO
from PIL import Image
import torch
import torch.nn as nn
from torchvision import models, transforms

# ── Constants ─────────────────────────────────────────────────────────
IMG_SIZE = (224, 224)
CLASS_NAMES = ["NORMAL", "PNEUMONIA"]
GUARDRAIL_CLASSES = ["LUNG", "NOT_LUNG"]
THRESHOLD = 0.80  # Optimized threshold for >90% acc, prec, recall
MEAN = [0.485, 0.456, 0.406]
STD = [0.229, 0.224, 0.225]

# Force CPU - ensures the app works without GPU
DEVICE = torch.device("cpu")

# Global model instances
_model = None
_guardrail = None

# Preprocessing transform (shared by both models)
_transform = transforms.Compose([
    transforms.Resize(IMG_SIZE),
    transforms.ToTensor(),
    transforms.Normalize(MEAN, STD),
])


def _find_weights(filename):
    """Search common locations for a weights file."""
    locations = [
        os.path.join(os.path.dirname(__file__), filename),
        os.path.join(os.path.dirname(__file__), "..", "saved_weights", filename),
        os.path.join(os.path.dirname(__file__), "saved_weights", filename),
    ]
    for p in locations:
        ap = os.path.abspath(p)
        if os.path.exists(ap):
            return ap
    return None


# ── Guardrail Model ───────────────────────────────────────────────────

def get_guardrail():
    """Load or return cached MobileNetV2 guardrail model."""
    global _guardrail

    if _guardrail is None:
        print("Loading Guardrail Model (MobileNetV2)...")
        weight_path = _find_weights("guardrail_mobilenet.pth")
        if not weight_path:
            print("  WARNING: Guardrail weights not found. Guardrail disabled.")
            return None

        model = models.mobilenet_v2()
        model.classifier[1] = nn.Linear(model.last_channel, 2)
        model.load_state_dict(
            torch.load(weight_path, map_location=DEVICE, weights_only=True)
        )
        model.to(DEVICE)
        model.eval()
        _guardrail = model

        size_mb = os.path.getsize(weight_path) / (1024 * 1024)
        print(f"  Loaded: {weight_path} ({size_mb:.1f} MB)")
        print(f"  Classes: {GUARDRAIL_CLASSES}")
        print("  Guardrail ready.")

    return _guardrail


def _pixel_validate(image_bytes: bytes) -> dict:
    """
    Server-side pixel validation (same logic as Swash_TB validateXrayImage).
    Rejects colored images, too-dark/too-bright, and uniform images.
    This is an un-bypassable backup even if browser serves cached JS.
    """
    img = Image.open(BytesIO(image_bytes)).convert("RGB")
    img_small = img.resize((100, 100))
    pixels = list(img_small.getdata())

    total_sat = 0
    bright = 0
    dark = 0
    mid = 0
    n = len(pixels)

    for r, g, b in pixels:
        mx = max(r, g, b)
        mn = min(r, g, b)
        s = (mx - mn) / mx if mx != 0 else 0
        total_sat += s

        brightness = (r + g + b) / 3
        if brightness > 200:
            bright += 1
        elif brightness < 50:
            dark += 1
        else:
            mid += 1

    avg_sat = total_sat / n
    bright_r = bright / n
    dark_r = dark / n
    mid_r = mid / n

    is_low_sat = avg_sat < 0.08
    has_good_spread = mid_r > 0.3 or (bright_r > 0.1 and dark_r < 0.7)
    not_uniform = not (dark_r > 0.8 or bright_r > 0.8)

    if not is_low_sat:
        return {"valid": False, "reason": "Image contains color (not grayscale). Only chest X-ray radiographs are accepted."}
    if not has_good_spread:
        return {"valid": False, "reason": "Image appears too dark or uniform. Not a valid chest X-ray."}
    if not not_uniform:
        return {"valid": False, "reason": "Image lacks typical X-ray contrast distribution."}
    return {"valid": True}


def validate_lung_image(image_bytes: bytes) -> dict:
    """
    Validate whether an image is a chest lung X-ray.
    Layer 1: Pixel validation (color, brightness, uniformity)
    Layer 2: MobileNetV2 neural guardrail (lung vs non-lung)
    """
    # Layer 1: Pixel validation (un-bypassable server-side check)
    pixel_check = _pixel_validate(image_bytes)
    if not pixel_check["valid"]:
        return {
            "valid": False,
            "confidence": 1.0,
            "prob_lung": 0.0,
            "prob_not_lung": 1.0,
            "reason": pixel_check["reason"],
        }

    # Layer 2: MobileNetV2 neural guardrail
    guardrail = get_guardrail()

    if guardrail is None:
        return {"valid": True, "confidence": 1.0, "reason": "Guardrail model not loaded"}

    img = Image.open(BytesIO(image_bytes)).convert("RGB")
    tensor = _transform(img).unsqueeze(0).to(DEVICE)

    with torch.no_grad():
        output = guardrail(tensor)
        probs = torch.nn.functional.softmax(output, dim=1)[0]

    prob_lung = float(probs[0])      # Class 0 = LUNG
    prob_not_lung = float(probs[1])  # Class 1 = NOT_LUNG

    is_lung = prob_lung > 0.5
    return {
        "valid": is_lung,
        "confidence": round(prob_lung if is_lung else prob_not_lung, 4),
        "prob_lung": round(prob_lung, 4),
        "prob_not_lung": round(prob_not_lung, 4),
        "reason": "Valid chest radiograph" if is_lung else "Image does not appear to be a chest lung X-ray",
    }


# ── Pneumonia Model ───────────────────────────────────────────────────

def get_model():
    """Load or return cached DenseNet-121 pneumonia model."""
    global _model

    if _model is None:
        print("=" * 50)
        print("Loading Pneumonia Classification Model")
        print("=" * 50)

        weight_path = _find_weights("densenet121_v3.pth")
        if not weight_path:
            raise FileNotFoundError("DenseNet-121 weights not found.")

        model = models.densenet121()
        model.classifier = nn.Linear(model.classifier.in_features, 2)
        model.load_state_dict(
            torch.load(weight_path, map_location=DEVICE, weights_only=True)
        )
        model.to(DEVICE)
        model.eval()

        _model = model
        size_mb = os.path.getsize(weight_path) / (1024 * 1024)
        print(f"  Loaded: {weight_path} ({size_mb:.1f} MB)")
        print(f"  Device: {DEVICE}")
        print(f"  Threshold: {THRESHOLD}")
        print("  Model ready for inference!")
        print("=" * 50)

    return _model


def predict_image_bytes(image_bytes: bytes) -> dict:
    """Run pneumonia classification on image bytes."""
    model = get_model()
    img = Image.open(BytesIO(image_bytes)).convert("RGB")
    tensor = _transform(img).unsqueeze(0).to(DEVICE)

    with torch.no_grad():
        output = model(tensor)
        probs = torch.nn.functional.softmax(output, dim=1)[0]

    prob_normal = float(probs[0])
    prob_pneumonia = float(probs[1])

    is_pneumonia = prob_pneumonia >= THRESHOLD
    label = "PNEUMONIA" if is_pneumonia else "NORMAL"
    confidence = prob_pneumonia if is_pneumonia else prob_normal

    return {
        "prediction": label,
        "confidence": round(confidence, 4),
        "prob_normal": round(prob_normal, 4),
        "prob_pneumonia": round(prob_pneumonia, 4),
        "threshold": THRESHOLD,
    }


if __name__ == "__main__":
    print("\n--- Testing Models ---\n")
    get_guardrail()
    get_model()
    print("Both models loaded successfully.")
