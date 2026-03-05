import requests
import os
import json

BASE_URL = "http://localhost:10000"

def test_image(image_path, expected_label):
    print(f"\nTesting: {image_path}")
    print(f"Expected: {expected_label}")
    
    if not os.path.exists(image_path):
        print("  ❌ Image not found")
        return

    try:
        with open(image_path, "rb") as f:
            files = {"file": (os.path.basename(image_path), f, "image/jpeg")}
            params = {"confidence": 0.1}
            resp = requests.post(f"{BASE_URL}/predict", files=files, params=params)
        
        if resp.status_code == 200:
            data = resp.json()
            top_pred = data.get("top_prediction", {})
            pred_disease = top_pred.get("disease", "N/A")
            confidence = top_pred.get("confidence", 0)
            
            print(f"  Result: {pred_disease} ({confidence:.1%})")
            if pred_disease.lower() == expected_label.lower():
                print("  ✅ CORRECT")
            else:
                print("  ❌ INCORRECT")
        else:
            print(f"  ❌ Error: {resp.status_code} - {resp.text}")
    except Exception as e:
        print(f"  ❌ Failed: {e}")

if __name__ == "__main__":
    tests = [
        (r"e:\backend-prediction\dataset\val\Dental Disease in Cat\Image_14.jpg", "Dental Disease in Cat"),
        (r"e:\backend-prediction\dataset\val\Dental Disease in Dog\Image_14.jpg", "Dental Disease in Dog"),
        (r"e:\backend-prediction\dataset\val\Worm Infection in Dog\Image_18.jpg", "Worm Infection in Dog"),
    ]
    
    for img, label in tests:
        test_image(img, label)
