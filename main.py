# Pneumonia Classification API - FastAPI Server
# With MobileNetV2 neural guardrail for lung X-ray validation
import os
from fastapi import FastAPI, File, UploadFile, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, FileResponse
from fastapi.staticfiles import StaticFiles
from fastapi import Request

from model import predict_image_bytes, get_model, validate_lung_image, get_guardrail

app = FastAPI(
    title="PneumoScan AI API",
    description="AI-powered Chest X-ray Pneumonia Detection with neural guardrail validation.",
    version="1.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.on_event("startup")
async def startup_event():
    """Pre-load both models on startup."""
    print("Pre-loading models...")
    get_guardrail()
    get_model()
    print("All models ready for inference!")


# ── Serve Frontend ────────────────────────────────────────────────────
frontend_path = os.path.join(os.path.dirname(__file__), "public")

if os.path.exists(frontend_path):
    print(f"Serving frontend from: {frontend_path}")

    img_dir = os.path.join(frontend_path, "img")
    if os.path.exists(img_dir):
        app.mount("/img", StaticFiles(directory=img_dir), name="img")

    assets_dir = os.path.join(frontend_path, "assets")
    if os.path.exists(assets_dir):
        app.mount("/assets", StaticFiles(directory=assets_dir), name="assets")

    @app.get("/")
    async def serve_index():
        return FileResponse(os.path.join(frontend_path, "index.html"))

    @app.middleware("http")
    async def spa_middleware(request: Request, call_next):
        response = await call_next(request)
        if (
            response.status_code == 404
            and not request.url.path.startswith("/predict")
            and not request.url.path.startswith("/health")
            and not request.url.path.startswith("/validate")
        ):
            index = os.path.join(frontend_path, "index.html")
            if os.path.exists(index):
                return FileResponse(index)
        return response
else:
    print("Warning: Frontend not found. API-only mode.")

    @app.get("/")
    async def root():
        return {"status": "PneumoScan AI API Running (Frontend not found)"}


@app.get("/health")
async def health_check():
    """Health check endpoint."""
    return {
        "status": "healthy",
        "models": {
            "pneumonia": "DenseNet-121 v3",
            "guardrail": "MobileNetV2",
        },
        "device": "CPU",
    }


@app.post("/validate")
async def validate(file: UploadFile = File(...)):
    """
    Validate whether an uploaded image is a valid chest lung X-ray.
    Uses the MobileNetV2 neural guardrail model.
    """
    allowed_types = ["image/png", "image/jpeg", "image/jpg"]
    if file.content_type not in allowed_types:
        raise HTTPException(
            status_code=400,
            detail=f"Invalid file type: {file.content_type}. Allowed: PNG, JPG, JPEG",
        )

    try:
        image_bytes = await file.read()
        result = validate_lung_image(image_bytes)

        return JSONResponse(
            content={
                "valid": result["valid"],
                "confidence": result["confidence"],
                "prob_lung": result.get("prob_lung", 0),
                "prob_not_lung": result.get("prob_not_lung", 0),
                "reason": result["reason"],
            }
        )
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Validation failed: {str(e)}")


@app.post("/predict")
async def predict(file: UploadFile = File(...)):
    """
    Classify a chest X-ray image as NORMAL or PNEUMONIA.
    Runs guardrail check first, then pneumonia classification.
    """
    allowed_types = ["image/png", "image/jpeg", "image/jpg"]
    if file.content_type not in allowed_types:
        raise HTTPException(
            status_code=400,
            detail=f"Invalid file type: {file.content_type}. Allowed: PNG, JPG, JPEG",
        )

    try:
        image_bytes = await file.read()

        # Step 1: Guardrail validation
        guard_result = validate_lung_image(image_bytes)
        if not guard_result["valid"]:
            return JSONResponse(
                status_code=422,
                content={
                    "success": False,
                    "rejected": True,
                    "reason": guard_result["reason"],
                    "confidence": guard_result["confidence"],
                    "prob_lung": guard_result.get("prob_lung", 0),
                    "prob_not_lung": guard_result.get("prob_not_lung", 0),
                },
            )

        # Step 2: Pneumonia classification
        result = predict_image_bytes(image_bytes)

        return JSONResponse(
            content={
                "success": True,
                "rejected": False,
                "filename": file.filename,
                "prediction": result["prediction"],
                "confidence": result["confidence"],
                "prob_normal": result["prob_normal"],
                "prob_pneumonia": result["prob_pneumonia"],
                "threshold": result["threshold"],
                "message": f"Classification: {result['prediction']} (Confidence: {result['confidence']*100:.1f}%)",
            }
        )

    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Prediction failed: {str(e)}")


if __name__ == "__main__":
    import uvicorn

    host = os.getenv("HOST_IP", "0.0.0.0")
    port = int(os.getenv("PORT", 8000))

    print(f"Starting PneumoScan AI on {host}:{port}")
    uvicorn.run(app, host=host, port=port)
