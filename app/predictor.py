"""
YOLOv8-based pet disease CLASSIFICATION module.
Handles model loading, image inference, and result processing.

This uses YOLOv8-cls (classification) instead of detection,
since the dataset is organized into class folders without bounding boxes.
"""

import os
import logging
import cv2
import numpy as np
from ultralytics import YOLO

logger = logging.getLogger(__name__)

# Path to the models
DETECTION_MODEL_PATH = "yolov8n.pt"  # Pretrained YOLOv8 nano for object detection
CLASSIFICATION_MODEL_PATH = os.path.join("model", "best.pt")  # Your 22-class disease classifier

# Global variables for models (lazy loading)
pet_detector = None
disease_classifier = None


def load_models():
    """Load both YOLOv8 models. Initialize if not already loaded."""
    global pet_detector, disease_classifier
    
    # 1. Load Pet Detection Model (Stage 1)
    if pet_detector is None:
        try:
            logger.info(f"Loading YOLOv8 pet detection model: {DETECTION_MODEL_PATH}")
            pet_detector = YOLO(DETECTION_MODEL_PATH)
        except Exception as e:
            logger.error(f"Error loading pet detection model: {e}")
            raise e

    # 2. Load Disease Classification Model (Stage 2)
    if disease_classifier is None:
        if not os.path.exists(CLASSIFICATION_MODEL_PATH):
            logger.warning(
                f"Classification model not found at {CLASSIFICATION_MODEL_PATH}. "
                "Disease prediction will fail. "
            )
            return pet_detector, None
        try:
            logger.info(f"Loading YOLOv8 disease classification model: {CLASSIFICATION_MODEL_PATH}")
            disease_classifier = YOLO(CLASSIFICATION_MODEL_PATH)
        except Exception as e:
            logger.error(f"Error loading classification model: {e}")
            raise e
            
    return pet_detector, disease_classifier


# Legacy function name for compatibility with main.py if needed, 
# but main.py should ideally call load_models()
def load_model():
    return load_models()


def get_model_info() -> dict:
    """Return info about the currently loaded models."""
    detector_loaded = pet_detector is not None
    classifier_loaded = disease_classifier is not None
    
    return {
        "pet_detector": {
            "loaded": detector_loaded,
            "model": DETECTION_MODEL_PATH,
            "type": "detection (COCO)"
        },
        "disease_classifier": {
            "loaded": classifier_loaded,
            "model": CLASSIFICATION_MODEL_PATH,
            "exists": os.path.exists(CLASSIFICATION_MODEL_PATH),
            "type": "classification",
            "num_classes": len(disease_classifier.names) if classifier_loaded else 0
        }
    }


def predict_image(image_path: str, confidence_threshold: float = 0.3) -> list:
    """
    Run two-stage inference:
    1. Detect if image contains a cat or dog.
    2. If found, crop and run disease classification.
    """
    detector, classifier = load_models()

    if classifier is None:
        raise FileNotFoundError(f"Classification model missing at {CLASSIFICATION_MODEL_PATH}")

    # --- Stage 1: Pet Detection ---
    logger.info(f"Stage 1: Running pet detection on {image_path}")
    # We only care about classes 15 (cat) and 16 (dog) in COCO
    # But names might vary if the model is different. 
    # For ultralytics pretrained yolov8n, classes are 15: cat, 16: dog.
    detection_results = detector(image_path, conf=0.5)  # Threshold 0.5 as requested
    
    pet_detected = False
    best_pet_box = None
    
    for result in detection_results:
        # Check detected objects
        for box in result.boxes:
            class_id = int(box.cls[0])
            label = detector.names[class_id]
            
            if label in ["dog", "cat"]:
                pet_detected = True
                # Keep the one with highest confidence or first found
                best_pet_box = box
                break
        if pet_detected:
            break

    if not pet_detected:
        # This will be caught in main.py and returned as a specific error
        raise ValueError("No dog or cat detected. Please upload a valid pet image.")

    # Stage 2: Disease Classification
    logger.info(f"Stage 2: Running disease classification on cropped pet")
    
    # Get the cropped image from the detection result
    img = cv2.imread(image_path)
    if img is None:
        raise ValueError(f"Could not read image at {image_path}")

    x1, y1, x2, y2 = map(int, best_pet_box.xyxy[0])
    # Ensure coordinates are within image bounds
    h, w = img.shape[:2]
    x1, y1 = max(0, x1), max(0, y1)
    x2, y2 = min(w, x2), min(h, y2)
    
    cropped_img = img[y1:y2, x1:x2]

    # Run classifier on the cropped image
    cls_results = classifier(cropped_img)

    predictions = []
    for result in cls_results:
        if result.probs is None:
            continue

        probs = result.probs
        top5_indices = probs.top5
        top5_confs = probs.top5conf.tolist()

        for idx, conf in zip(top5_indices, top5_confs):
            if conf >= confidence_threshold:
                class_name = classifier.names[idx]
                predictions.append({
                    "disease": class_name,
                    "confidence": round(float(conf), 4),
                    "pet_type": detector.names[int(best_pet_box.cls[0])]
                })

    predictions.sort(key=lambda x: x["confidence"], reverse=True)
    return predictions
