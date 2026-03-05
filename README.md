<p align="center">
  <img src="assets/banner.png" alt="Pet Disease API Banner" width="800">
</p>

# 🐾 Pet Disease Prediction API

<p align="center">
  <a href="https://github.com/ultralytics/ultralytics"><img src="https://img.shields.io/badge/Model-YOLOv8-blueviolet?style=for-the-badge&logo=pytorch" alt="YOLOv8"></a>
  <a href="https://fastapi.tiangolo.com/"><img src="https://img.shields.io/badge/Framework-FastAPI-009688?style=for-the-badge&logo=fastapi" alt="FastAPI"></a>
  <a href="https://render.com/"><img src="https://img.shields.io/badge/Deployment-Render-46E3B7?style=for-the-badge&logo=render" alt="Render"></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-MIT-yellow?style=for-the-badge" alt="License"></a>
</p>

---

### 🌟 Overview

A **high-performance, production-ready AI solution** for detecting and classifying common pet diseases from images. This API leverages a fine-tuned **YOLOv8 (Ultralytics)** classification model to provide instant diagnosis suggestions for 22 distinct pet disease categories across cats and dogs.

> [!IMPORTANT]
> **Production Ready:** Built with FastAPI, asynchronous processing, and pre-configured for one-click deployment on Render.

---

### 🏗️ Architecture Flow

```mermaid
graph LR
    A[📱 User Image] -->|POST /predict| B(🚀 FastAPI Server)
    B --> C{🧠 YOLOv8 Model}
    C -->|Classify| D[📊 Prediction + Confidence]
    D --> E[📚 Disease Knowledge Base]
    E -->|Enrich| F(✅ Full Diagnosis JSON)
    F -->|Response| G[📱 User App/UI]
```

---

### 🔥 Key Features

- **🎯 High Accuracy**: Uses state-of-the-art YOLOv8 classification for pet conditions.
- **⚡ Ultra-fast Inference**: Optimized for low-latency response times using FastAPI.
- **📖 Rich Knowledge Base**: Every prediction comes with descriptions, recommended treatments, severity levels, and prevention tips.
- **🛠️ Developer-First**: Automatic Swagger (OpenAPI) and ReDoc documentation.
- **🌍 Universal Input**: Supports common image formats including `JPG`, `PNG`, and `WEBP`.
- **🚀 One-Click Deploy**: Fully compatible with Render including automatic health checks and ENV configuration.

---

### 🛠️ Technology Stack

| Component | Technology | Logo |
| :--- | :--- | :---: |
| **Backend** | [FastAPI](https://fastapi.tiangolo.com/) | ![FastAPI](https://img.shields.io/badge/-009688?style=flat&logo=fastapi&logoColor=white) |
| **Deep Learning** | [Ultralytics YOLOv8](https://docs.ultralytics.com/) | ![PyTorch](https://img.shields.io/badge/-EE4C2C?style=flat&logo=pytorch&logoColor=white) |
| **Language** | Python 3.10+ | ![Python](https://img.shields.io/badge/-3776AB?style=flat&logo=python&logoColor=white) |
| **Processing** | OpenCV & Pillow | ![OpenCV](https://img.shields.io/badge/-5C3EE8?style=flat&logo=opencv&logoColor=white) |
| **Web Server** | Uvicorn | ![Uvicorn](https://img.shields.io/badge/-34495E?style=flat&logo=gunicorn&logoColor=white) |

---

### � Quick Start

#### 1. Setup Environment
```bash
# Clone the repository
git clone https://github.com/Eswarchinthakayala-webdesign/PetDiseaseApi.git
cd PetDiseaseApi

# Create & activate virtual environment
python -m venv venv
# On Windows:
venv\Scripts\activate
# On Linux/macOS:
source venv/bin/activate

# Install dependencies
pip install -r requirements.txt
```

#### 2. Model Setup
The API requires the trained model file at `model/best.pt`. If you haven't trained it yet:
```bash
python scripts/train_model.py
```

#### 3. Run Locally
```bash
uvicorn app.main:app --host 0.0.0.0 --port 10000 --reload
```
Visit **`http://localhost:10000/docs`** to explore the interactive API playground.

---

### 🧪 Testing & Validation

We provide several utility scripts in the `scripts/` directory to help you validate the model and API performance.

| Script | Purpose | Run Command |
| :--- | :--- | :--- |
| **Local API Test** | Validates the local server with a test image | `python scripts/test_api.py` |
| **Remote API Test** | Validates the production deployment on Render | `python scripts/test_remote.py` |
| **Specific Test** | Tests a specific disease category with custom data | `python scripts/test_specific.py` |

#### Example: Running a Remote Test
```bash
python scripts/test_remote.py
```
> [!TIP]
> Use `scripts/test_remote.py` to check if your Render instance has correctly loaded the model and is ready for production traffic.

---

### 🛰️ API Reference

| Endpoint | Method | Description |
| :--- | :--- | :--- |
| `/predict` | `POST` | Upload image for disease classification |
| `/diseases` | `GET` | Catalog of all 22 supported diseases |
| `/diseases/{name}`| `GET` | Detailed info for a specific disease |
| `/health` | `GET` | System heartbeat & model status |

<details>
<summary><b>Example Prediction Response (Click to Expand)</b></summary>

```json
{
  "success": true,
  "filename": "cat_eye_infection.jpg",
  "top_prediction": {
    "disease": "eye infection in cat",
    "confidence": 0.942,
    "description": "Redness, swelling, or discharge from the cat's eye...",
    "treatment": "Antibiotic eye drops or ointment prescribed by a vet.",
    "severity": "medium",
    "prevention": "Maintain clean living environment and avoid irritants."
  },
  "processing_time_seconds": 0.145
}
```
</details>

---

### 📦 Project Structure

```text
├── 📂 app/                # Application Core
│   ├── main.py            # FastAPI Entry Point
│   ├── predictor.py       # ML Inference Logic
│   ├── disease_info.py    # Curated Medical Database
│   └── utils.py           # File & Input Validation Helpers
├── 📂 assets/             # Branding & Shared Resources
├── 📂 model/              # Serialized Weights (best.pt)
├── 📂 scripts/            # Utility & Training Scripts
├── render.yaml            # Render Blueprint
└── requirements.txt       # Project Dependencies
```

---

### 🌐 Cloud Deployment

The repository includes a `render.yaml` file for **seamless deployment on Render**.

1. Create a new **Blueprint** on [Render Dashboard](https://dashboard.render.com/).
2. Select this repository.
3. Render will automatically provision the **Web Service** using the settings in the yaml file.

---

### 🩺 Supported Diseases (22 Categories)

<details>
<summary><b>View complete list of detectable conditions</b></summary>

#### 🐱 For Cats
- Dental Disease
- Ear Mites
- Eye Infection
- Feline Leukemia
- Feline Panleukopenia
- Fungal Infection
- Ringworm
- Scabies
- Skin Allergy
- Urinary Tract Infection
- Worm Infection

#### 🐶 For Dogs
- Dental Disease
- Distemper
- Eye Infection
- Fungal Infection
- Hot Spots
- Kennel Cough
- Mange
- Parvovirus
- Skin Allergy
- Tick Infestation
- Worm Infection

</details>

---

### 📄 License & Credits

- Licensed under the **MIT License**.
- Developed with ❤️ for Pet Care.

> [!CAUTION]
> **Medical Disclaimer:** This tool is intended for informational and educational purposes only. It is NOT a substitute for professional veterinary diagnosis or treatment. Always consult with a licensed veterinarian for medical concerns.

