# 🐾 Pet Disease Prediction API

![Pet Disease API Banner](banner.png)

A high-performance, production-ready REST API for detecting and classifying common pet diseases from images. This project utilizes a **YOLOv8** classification model trained on a custom dataset of 22 distinct pet disease categories across cats and dogs.

---

## 🚀 Key Features

*   **Deep Learning Prediction**: High-confidence classification using YOLOv11/v8 deep learning architecture.
*   **Comprehensive Knowledge Base**: Includes detailed disease descriptions, recommended treatments, severity levels, and prevention strategies.
*   **FastAPI Powered**: Asynchronous, high-performance API endpoints for low-latency inference.
*   **Universal Image Support**: Handles JPG, PNG, WEBP, and more.
*   **Interactive Documentation**: Automatic generation of Swagger/OpenAPI documentation.
*   **Production Ready**: Ready for deployment on platforms like Render or Fly.io.

---

## 🛠️ Technology Stack

| Component | Technology |
| :--- | :--- |
| **Backend Framework** | [FastAPI](https://fastapi.tiangolo.com/) |
| **AI Model** | [Ultralytics YOLOv11](https://docs.ultralytics.com/) |
| **Python Version** | 3.10+ |
| **Image Processing** | Pillow (PIL), OpenCV |
| **Server** | Uvicorn |
| **Containerization** | Render / Docker ready |

---

## 📦 Project Structure

```text
├── app/                  # Main application package
│   ├── main.py           # FastAPI entry point & routes
│   ├── predictor.py      # YOLOv8 inference logic
│   ├── disease_info.py   # Curated disease database
│   └── utils.py          # Helper functions (file handling, validation)
├── model/                # Model weights (stored as best.pt)
├── static/               # Assets (banners, icons)
├── requirements.txt      # Dependency list
├── render.yaml           # Deployment configuration
└── test_api.py           # Testing suite
```

---

## 🚀 Getting Started

### 1. Prerequisites
- Python 3.10 or higher
- (Optional but recommended) A virtual environment

### 2. Installation
```bash
git clone <your-repo-url>
cd backend-prediction
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate
pip install -r requirements.txt
```

### 3. Model Setup
The API requires the trained model file at `model/best.pt`. If you haven't trained it yet:
```bash
python train_model.py
```
This will train the model and save the weights.

---

## 🐳 Running the API

### Local Server
```bash
uvicorn app.main:app --host 0.0.0.0 --port 10000 --reload
```
Once running, visit `http://localhost:10000/docs` to interact with the API.

### Prediction Example (cURL)
```bash
curl -X POST "http://localhost:10000/predict" \
     -H "Content-Type: multipart/form-data" \
     -F "file=@your_pet_image.jpg"
```

---

## 🛡️ Supported Diseases (22 Categories)
Our model identifies a wide range of conditions, including:
- **Cats**: Dental Disease, Ear Mites, Eye Infection, Feline Leukemia, Feline Panleukopenia, Fungal Infection, Ringworm, Scabies, Skin Allergy, Urinary Tract Infection, Worm Infection.
- **Dogs**: Dental Disease, Distemper, Eye Infection, Fungal Infection, Hot Spots, Kennel Cough, Mange, Parvovirus, Skin Allergy, Tick Infestation, Worm Infection.

---

## 🌐 Deployment on Render

This project is configured for one-click deployment on [Render](https://render.com/).
1. Connect your GitHub repository to Render.
2. Select **New Web Service**.
3. Render will automatically detect the `render.yaml` file and configure the service for you.

---

## 📄 License
This project is licensed under the MIT License - see the LICENSE file for details.

## ⚕️ Disclaimer
*This tool is intended for informational purposes only and is not a substitute for professional veterinary advice, diagnosis, or treatment. Always consult with a qualified veterinarian regarding your pet's health.*
