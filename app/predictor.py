"""
YOLOv8-based pet disease CLASSIFICATION module.
Handles model loading, image inference, and result processing.

This uses YOLOv8-cls (classification) instead of detection,
since the dataset is organized into class folders without bounding boxes.
"""

import os
import logging
from ultralytics import YOLO

logger = logging.getLogger(__name__)

# Path to the model relative to the execution root
MODEL_PATH = os.path.join("model", "best.pt")

# Initialize the model as None (lazy loading)
model = None


def load_model():
    """Load the YOLOv8 classification model. Initialize if not already loaded."""
    global model
    if model is None:
        if not os.path.exists(MODEL_PATH):
            logger.warning(
                f"Model file not found at {MODEL_PATH}. "
                "Predictions will fail unless it's present. "
                "Run 'python train_model.py' to train the model first."
            )
            return None
        try:
            logger.info(f"Loading YOLOv8 classification model from {MODEL_PATH}")
            model = YOLO(MODEL_PATH)
            logger.info(
                f"Model loaded successfully. "
                f"Classes: {list(model.names.values()) if hasattr(model, 'names') else 'unknown'}"
            )
        except Exception as e:
            logger.error(f"Error loading model: {e}")
            raise e
    return model


def get_model_info() -> dict:
    """Return info about the currently loaded model."""
    if model is None:
        return {
            "loaded": False,
            "model_path": MODEL_PATH,
            "exists": os.path.exists(MODEL_PATH),
            "type": "classification",
        }
    return {
        "loaded": True,
        "model_path": MODEL_PATH,
        "type": "classification",
        "classes": model.names if hasattr(model, "names") else {},
        "num_classes": len(model.names) if hasattr(model, "names") else 0,
    }


def predict_image(image_path: str, confidence_threshold: float = 0.3) -> list:
    """
    Run YOLOv8 classification inference on the given image path.
    Returns a list of dicts with disease names and confidence scores.

    Args:
        image_path: Path to the image file to analyze.
        confidence_threshold: Minimum confidence score (0-1) to include a prediction.

    Returns:
        List of prediction dictionaries containing:
        - disease: Name of the detected disease
        - confidence: Confidence score (0-1)
    """
    yolo_model = load_model()
    if yolo_model is None:
        raise FileNotFoundError(
            "YOLOv8 model file is missing. "
            "Please run 'python train_model.py' to train the model first."
        )

    logger.info(f"Running classification inference on {image_path}")
    results = yolo_model(image_path)

    predictions = []

    for result in results:
        # Classification results have 'probs' attribute
        if result.probs is None:
            continue

        probs = result.probs
        # Get top-5 predictions
        top5_indices = probs.top5
        top5_confs = probs.top5conf.tolist()

        for idx, conf in zip(top5_indices, top5_confs):
            if conf >= confidence_threshold:
                class_name = yolo_model.names[idx]
                predictions.append({
                    "disease": class_name,
                    "confidence": round(float(conf), 4),
                })

    # Sort by confidence (highest first)
    predictions.sort(key=lambda x: x["confidence"], reverse=True)

    return predictions
