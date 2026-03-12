
import os
import sys
import cv2
import logging

# Add app to path
sys.path.insert(0, os.path.abspath(os.curdir))

from app.predictor import predict_image, load_models

logging.basicConfig(level=logging.INFO)

def test():
    image_path = "test_image.jpg"
    if not os.path.exists(image_path):
        print(f"Test image {image_path} not found.")
        return

    print("--- Testing load_models ---")
    detector, classifier = load_models()
    print(f"Detector: {detector}")
    print(f"Classifier: {classifier}")

    print("\n--- Testing predict_image ---")
    try:
        results = predict_image(image_path)
        print(f"Results: {results}")
    except ValueError as e:
        print(f"Validation Error: {e}")
    except Exception as e:
        print(f"Error: {e}")

if __name__ == "__main__":
    test()
