"""
Pet Disease Prediction API — FastAPI Application

A production-ready API for detecting pet diseases from images
using a YOLOv8 classification deep learning model. Supports image upload,
prediction, and returns disease details including description, treatment,
severity, and prevention tips.
"""

import sys
import os
import time
import logging
from datetime import datetime, timezone

# Allow direct execution by adding the parent directory to the Python path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from fastapi import FastAPI, UploadFile, File, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from app.predictor import predict_image, get_model_info
from app.disease_info import get_disease_info, get_all_diseases
from app.utils import (
    is_allowed_file,
    save_upload_file,
    cleanup_file,
    get_file_size,
    MAX_FILE_SIZE,
)

# ─── Logging ─────────────────────────────────────────────────────────────────
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
)
logger = logging.getLogger(__name__)

# ─── FastAPI App ─────────────────────────────────────────────────────────────
app = FastAPI(
    title="Pet Disease Prediction API",
    description=(
        "Upload an image of your pet and get AI-powered disease classification "
        "using a YOLOv8 deep learning model trained on 22 disease categories. "
        "The API returns the predicted disease, confidence score, description, "
        "treatment, severity, and prevention tips."
    ),
    version="2.0.0",
    docs_url="/docs",
    redoc_url="/redoc",
)

# ─── CORS Middleware ─────────────────────────────────────────────────────────
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# ─── Track API start time ───────────────────────────────────────────────────
START_TIME = datetime.now(timezone.utc)


# ═══════════════════════════════════════════════════════════════════════════════
# STARTUP
# ═══════════════════════════════════════════════════════════════════════════════
@app.on_event("startup")
async def startup_event():
    """Startup routine: pre-load the YOLO classification model if available."""
    logger.info("🚀 Starting Pet Disease Prediction API v2.0.0")
    from app.predictor import load_model
    try:
        load_model()
    except Exception as e:
        logger.error(f"Failed to load model during startup: {e}")


# ═══════════════════════════════════════════════════════════════════════════════
# ENDPOINTS
# ═══════════════════════════════════════════════════════════════════════════════

# ── Root ──────────────────────────────────────────────────────────────────────
@app.get("/", tags=["Health"])
async def root():
    """Root endpoint — quick API status check."""
    return {
        "status": "ok",
        "message": "Pet Disease Prediction API is running",
        "version": "2.0.0",
        "docs": "/docs",
    }


# ── Health ────────────────────────────────────────────────────────────────────
@app.get("/health", tags=["Health"])
async def health_check():
    """
    Detailed health check including model status, uptime, and version info.
    """
    model_info = get_model_info()
    uptime = (datetime.now(timezone.utc) - START_TIME).total_seconds()

    return {
        "status": "healthy",
        "version": "2.0.0",
        "uptime_seconds": round(uptime, 2),
        "model": model_info,
        "timestamp": datetime.now(timezone.utc).isoformat(),
    }


# ── Diseases Catalog ─────────────────────────────────────────────────────────
@app.get("/diseases", tags=["Disease Info"])
async def list_diseases():
    """
    List all 22 diseases the model can detect, along with their
    description, treatment, severity, and prevention info.
    """
    diseases = get_all_diseases()
    return {
        "total": len(diseases),
        "diseases": diseases,
    }


# ── Single Disease Info ───────────────────────────────────────────────────────
@app.get("/diseases/{disease_name}", tags=["Disease Info"])
async def disease_detail(disease_name: str):
    """
    Get detailed information about a specific disease by name.
    Use URL-encoded names for diseases with spaces, e.g.,
    /diseases/dental%20disease%20in%20cat
    """
    info = get_disease_info(disease_name)
    return {
        "name": disease_name.lower().strip(),
        **info,
    }


# ── Predict ───────────────────────────────────────────────────────────────────
@app.post("/predict", tags=["Prediction"])
async def predict(
    file: UploadFile = File(..., description="Image file (JPG, JPEG, PNG, or WEBP)"),
    confidence: float = Query(
        default=0.3,
        ge=0.0,
        le=1.0,
        description="Minimum confidence threshold (0.0 – 1.0)",
    ),
):
    """
    **Predict pet disease from an uploaded image.**

    Upload a JPG, JPEG, PNG, or WEBP image of your pet's condition.
    The API will classify it using a YOLOv8 classification model trained
    on 22 pet disease categories and return:

    - **disease**: The classified disease name
    - **confidence**: How confident the model is (0 – 1)
    - **description**: What the disease is
    - **treatment**: Recommended treatment
    - **severity**: How serious it is (none / medium / high / critical)
    - **prevention**: How to prevent it
    """
    # 1. Validate file extension
    if not is_allowed_file(file.filename):
        raise HTTPException(
            status_code=400,
            detail="Invalid file type. Only JPG, JPEG, PNG, and WEBP are allowed.",
        )

    # 2. Check file size
    file_size = get_file_size(file)
    if file_size > MAX_FILE_SIZE:
        raise HTTPException(
            status_code=400,
            detail=f"File too large. Maximum size is {MAX_FILE_SIZE // (1024*1024)} MB.",
        )

    temp_file_path = None
    start_time = time.time()

    try:
        # 3. Save uploaded image temporarily
        temp_file_path = save_upload_file(file)
        logger.info(f"File '{file.filename}' saved temporarily at {temp_file_path}")

        # 4. Run classification prediction
        raw_predictions = predict_image(temp_file_path, confidence_threshold=confidence)

        # 5. Enrich predictions with disease info
        enriched_predictions = []
        for pred in raw_predictions:
            disease_name = pred["disease"]
            info = get_disease_info(disease_name)

            prediction_detail = {
                "disease": disease_name,
                "confidence": pred["confidence"],
                "description": info["description"],
                "treatment": info["treatment"],
                "severity": info.get("severity", "unknown"),
                "prevention": info.get("prevention", "Consult a veterinarian."),
            }
            enriched_predictions.append(prediction_detail)

        processing_time = round(time.time() - start_time, 3)
        logger.info(
            f"Classification for '{file.filename}' completed in {processing_time}s "
            f"— top prediction: "
            f"{enriched_predictions[0]['disease'] if enriched_predictions else 'none'}"
        )

        # Build response
        response = {
            "success": True,
            "filename": file.filename,
            "predictions": enriched_predictions,
            "total_predictions": len(enriched_predictions),
            "processing_time_seconds": processing_time,
            "confidence_threshold": confidence,
        }

        # Add a top-level 'top_prediction' for convenience
        if enriched_predictions:
            response["top_prediction"] = enriched_predictions[0]

        return response

    except ValueError as e:
        logger.warning(f"Validation failed for '{file.filename}': {e}")
        raise HTTPException(
            status_code=400,
            detail=str(e),
        )
    except FileNotFoundError as e:
        logger.error(f"Missing model file: {e}")
        raise HTTPException(
            status_code=500,
            detail=(
                "Model file is not available. "
                "Run 'python train_model.py' to train the model, "
                "then ensure model/best.pt exists."
            ),
        )
    except Exception as e:
        logger.error(f"Error during prediction: {e}")
        raise HTTPException(
            status_code=500,
            detail=f"An error occurred during prediction: {str(e)}",
        )
    finally:
        # Clean up the temporary file
        if temp_file_path:
            cleaned = cleanup_file(temp_file_path)
            if cleaned:
                logger.info(f"Cleaned up temporary file: {temp_file_path}")


# ═══════════════════════════════════════════════════════════════════════════════
# ERROR HANDLERS
# ═══════════════════════════════════════════════════════════════════════════════
@app.exception_handler(404)
async def not_found_handler(request, exc):
    return JSONResponse(
        status_code=404,
        content={
            "success": False,
            "detail": "The requested endpoint was not found.",
            "available_endpoints": ["/", "/health", "/predict", "/diseases", "/docs"],
        },
    )


@app.exception_handler(500)
async def server_error_handler(request, exc):
    return JSONResponse(
        status_code=500,
        content={
            "success": False,
            "detail": "An internal server error occurred. Please try again later.",
        },
    )


# ═══════════════════════════════════════════════════════════════════════════════
# DIRECT EXECUTION
# ═══════════════════════════════════════════════════════════════════════════════
if __name__ == "__main__":
    import uvicorn
    uvicorn.run("app.main:app", host="0.0.0.0", port=10000, reload=True)
