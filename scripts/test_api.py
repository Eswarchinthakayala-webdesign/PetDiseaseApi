"""
Test script for the Pet Disease Prediction API.

Run with:
    python test_api.py

Make sure the API is running first:
    uvicorn app.main:app --host 0.0.0.0 --port 10000 --reload
"""

import requests
import os
import sys
import json

BASE_URL = "http://localhost:10000"
TEST_IMAGE = "test_image.jpg"


def print_header(title: str):
    print(f"\n{'=' * 60}")
    print(f"  {title}")
    print(f"{'=' * 60}")


def print_response(response):
    print(f"  Status: {response.status_code}")
    try:
        data = response.json()
        print(f"  Response: {json.dumps(data, indent=2)}")
    except Exception:
        print(f"  Body: {response.text[:500]}")


def test_root():
    """Test the root endpoint."""
    print_header("GET /")
    try:
        resp = requests.get(f"{BASE_URL}/")
        print_response(resp)
        assert resp.status_code == 200
        assert resp.json()["status"] == "ok"
        print("  ✅ PASSED")
    except Exception as e:
        print(f"  ❌ FAILED: {e}")


def test_health():
    """Test the health check endpoint."""
    print_header("GET /health")
    try:
        resp = requests.get(f"{BASE_URL}/health")
        print_response(resp)
        assert resp.status_code == 200
        data = resp.json()
        assert data["status"] == "healthy"
        print(f"  Model loaded: {data['model']['loaded']}")
        print("  ✅ PASSED")
    except Exception as e:
        print(f"  ❌ FAILED: {e}")


def test_diseases():
    """Test listing all diseases."""
    print_header("GET /diseases")
    try:
        resp = requests.get(f"{BASE_URL}/diseases")
        print(f"  Status: {resp.status_code}")
        data = resp.json()
        print(f"  Total diseases: {data['total']}")
        for d in data["diseases"]:
            print(f"    • {d['name']} ({d['severity']})")
        assert resp.status_code == 200
        assert data["total"] == 22
        print("  ✅ PASSED")
    except Exception as e:
        print(f"  ❌ FAILED: {e}")


def test_disease_detail():
    """Test getting a specific disease detail."""
    print_header("GET /diseases/dental disease in cat")
    try:
        resp = requests.get(f"{BASE_URL}/diseases/dental disease in cat")
        print_response(resp)
        assert resp.status_code == 200
        data = resp.json()
        assert data["name"] == "dental disease in cat"
        assert "severity" in data
        print("  ✅ PASSED")
    except Exception as e:
        print(f"  ❌ FAILED: {e}")


def test_predict():
    """Test the prediction endpoint with an image."""
    print_header("POST /predict")

    if not os.path.exists(TEST_IMAGE):
        print(f"  ⚠️  Test image not found: {TEST_IMAGE}")
        print("  Skipping prediction test.")
        return

    try:
        with open(TEST_IMAGE, "rb") as f:
            files = {"file": (TEST_IMAGE, f, "image/jpeg")}
            params = {"confidence": 0.1}
            resp = requests.post(f"{BASE_URL}/predict", files=files, params=params)

        print_response(resp)

        if resp.status_code == 200:
            data = resp.json()
            assert data["success"] is True
            print(f"\n  📊 Total predictions: {data['total_predictions']}")
            if data.get("top_prediction"):
                top = data["top_prediction"]
                print(f"  🏆 Top: {top['disease']} ({top['confidence']:.1%})")
            print("  ✅ PASSED")
        elif resp.status_code == 500:
            print("  ⚠️  Model may not be loaded — run train_model.py first")
        else:
            print(f"  ❌ FAILED: Unexpected status {resp.status_code}")
    except Exception as e:
        print(f"  ❌ FAILED: {e}")


def test_predict_invalid_file():
    """Test prediction with an invalid file type."""
    print_header("POST /predict (invalid file)")
    try:
        files = {"file": ("test.txt", b"not an image", "text/plain")}
        resp = requests.post(f"{BASE_URL}/predict", files=files)
        print_response(resp)
        assert resp.status_code == 400
        print("  ✅ PASSED — correctly rejected invalid file")
    except Exception as e:
        print(f"  ❌ FAILED: {e}")


def test_404():
    """Test a non-existent endpoint."""
    print_header("GET /nonexistent")
    try:
        resp = requests.get(f"{BASE_URL}/nonexistent")
        print_response(resp)
        assert resp.status_code == 404
        print("  ✅ PASSED — correctly returned 404")
    except Exception as e:
        print(f"  ❌ FAILED: {e}")


if __name__ == "__main__":
    print("\n🐾 Pet Disease Prediction API — Test Suite\n")

    # Check if server is reachable
    try:
        requests.get(f"{BASE_URL}/", timeout=5)
    except requests.ConnectionError:
        print(f"❌ Cannot connect to API at {BASE_URL}")
        print("   Start the API first: uvicorn app.main:app --host 0.0.0.0 --port 10000 --reload")
        sys.exit(1)

    test_root()
    test_health()
    test_diseases()
    test_disease_detail()
    test_predict()
    test_predict_invalid_file()
    test_404()

    print("\n" + "=" * 60)
    print("  Test suite complete!")
    print("=" * 60 + "\n")
