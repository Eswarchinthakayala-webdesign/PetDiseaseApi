import requests
import os
import json

REMOTE_URL = "https://pet-disease-api.onrender.com"
TEST_IMAGE = r"e:\backend-prediction\test_image.jpg"

def test_remote_prediction():
    print(f"Testing Remote API: {REMOTE_URL}/predict")
    print(f"Using Image: {TEST_IMAGE}")
    
    if not os.path.exists(TEST_IMAGE):
        print(f"  ❌ Error: Image not found at {TEST_IMAGE}")
        return

    try:
        with open(TEST_IMAGE, "rb") as f:
            files = {"file": (os.path.basename(TEST_IMAGE), f, "image/jpeg")}
            params = {"confidence": 0.1}
            print("  Sending request... (this might take a moment if the server is waking up)")
            resp = requests.post(f"{REMOTE_URL}/predict", files=files, params=params, timeout=60)
        
        print(f"  Status Code: {resp.status_code}")
        
        if resp.status_code == 200:
            data = resp.json()
            print("\n--- 🏁 PREDICTION RESULTS ---")
            print(f"  Success: {data['success']}")
            print(f"  Top Label: {data['top_prediction']['disease']}")
            print(f"  Confidence: {data['top_prediction']['confidence']:.1%}")
            print(f"  Description: {data['top_prediction']['description'][:100]}...")
            print(f"  Treatment: {data['top_prediction']['treatment'][:100]}...")
            print("----------------------------\n")
        else:
            print(f"  ❌ Failed: {resp.text}")
            
    except Exception as e:
        print(f"  ❌ Error during request: {e}")

if __name__ == "__main__":
    test_remote_prediction()
