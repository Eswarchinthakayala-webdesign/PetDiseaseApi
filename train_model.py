"""
Train a YOLOv8 classification model on the pet disease dataset.

Dataset structure expected:
    data/
        Dental Disease in Cat/
            Image_1.jpg
            ...
        Skin Allergy in Dog/
            Image_1.jpg
            ...
        ...

This script will:
1. Organize the data into train/val splits
2. Train a YOLOv8-cls model
3. Export the best model to model/best.pt
"""

import os
import shutil
import random
from pathlib import Path

# ── Configuration ──────────────────────────────────────────────────────────────
DATA_DIR = r"c:\Users\hp\OneDrive\Desktop\data"
ORGANIZED_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "dataset")
MODEL_OUTPUT_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "model")
TRAIN_RATIO = 0.8  # 80% train, 20% val
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp"}
EPOCHS = 50
IMG_SIZE = 224
BATCH_SIZE = 16
MODEL_NAME = "yolov8n-cls"  # nano classification model (lightweight, fast)


def organize_dataset():
    """
    Organize images from the data folder into train/val splits
    in the format YOLOv8-cls expects:
        dataset/
            train/
                class_name/
                    image1.jpg
                    ...
            val/
                class_name/
                    image1.jpg
                    ...
    """
    print("=" * 60)
    print("📁 Organizing dataset into train/val splits...")
    print("=" * 60)

    # Clean up any existing organized dataset
    if os.path.exists(ORGANIZED_DIR):
        shutil.rmtree(ORGANIZED_DIR)

    train_dir = os.path.join(ORGANIZED_DIR, "train")
    val_dir = os.path.join(ORGANIZED_DIR, "val")

    os.makedirs(train_dir, exist_ok=True)
    os.makedirs(val_dir, exist_ok=True)

    total_train = 0
    total_val = 0
    class_count = 0

    # Iterate through each disease folder
    for class_name in sorted(os.listdir(DATA_DIR)):
        class_path = os.path.join(DATA_DIR, class_name)
        if not os.path.isdir(class_path):
            continue

        # Get all image files in this class
        images = [
            f for f in os.listdir(class_path)
            if os.path.isfile(os.path.join(class_path, f))
            and Path(f).suffix.lower() in IMAGE_EXTENSIONS
        ]

        if not images:
            print(f"  ⚠️  Skipping '{class_name}' — no images found")
            continue

        # Shuffle and split
        random.shuffle(images)
        split_idx = int(len(images) * TRAIN_RATIO)
        train_images = images[:split_idx]
        val_images = images[split_idx:]

        # Create class directories
        train_class_dir = os.path.join(train_dir, class_name)
        val_class_dir = os.path.join(val_dir, class_name)
        os.makedirs(train_class_dir, exist_ok=True)
        os.makedirs(val_class_dir, exist_ok=True)

        # Copy images
        for img in train_images:
            shutil.copy2(os.path.join(class_path, img), os.path.join(train_class_dir, img))
        for img in val_images:
            shutil.copy2(os.path.join(class_path, img), os.path.join(val_class_dir, img))

        total_train += len(train_images)
        total_val += len(val_images)
        class_count += 1

        print(f"  ✅ {class_name}: {len(train_images)} train / {len(val_images)} val")

    print(f"\n📊 Dataset Summary:")
    print(f"   Classes: {class_count}")
    print(f"   Train images: {total_train}")
    print(f"   Val images: {total_val}")
    print(f"   Total: {total_train + total_val}")
    print(f"   Dataset location: {ORGANIZED_DIR}\n")

    return class_count > 0


def train_model():
    """Train the YOLOv8 classification model."""
    from ultralytics import YOLO

    print("=" * 60)
    print("🚀 Starting YOLOv8 Classification Training...")
    print("=" * 60)
    print(f"   Model: {MODEL_NAME}")
    print(f"   Epochs: {EPOCHS}")
    print(f"   Image Size: {IMG_SIZE}")
    print(f"   Batch Size: {BATCH_SIZE}")
    print()

    # Load pretrained YOLOv8 classification model
    model = YOLO(f"{MODEL_NAME}.pt")

    # Train on our dataset
    results = model.train(
        data=ORGANIZED_DIR,
        epochs=EPOCHS,
        imgsz=IMG_SIZE,
        batch=BATCH_SIZE,
        project="runs",
        name="pet_disease_cls",
        exist_ok=True,
        patience=10,       # Early stopping patience
        save=True,
        verbose=True,
    )

    # Copy the best model to model/best.pt
    os.makedirs(MODEL_OUTPUT_DIR, exist_ok=True)

    best_model_src = os.path.join("runs", "pet_disease_cls", "weights", "best.pt")
    best_model_dst = os.path.join(MODEL_OUTPUT_DIR, "best.pt")

    if os.path.exists(best_model_src):
        shutil.copy2(best_model_src, best_model_dst)
        print(f"\n✅ Best model saved to: {best_model_dst}")
    else:
        # Try last.pt as fallback
        last_model_src = os.path.join("runs", "pet_disease_cls", "weights", "last.pt")
        if os.path.exists(last_model_src):
            shutil.copy2(last_model_src, best_model_dst)
            print(f"\n✅ Last model saved to: {best_model_dst}")
        else:
            print("\n❌ Could not find trained model weights!")
            return False

    print("\n🎉 Training complete!")
    return True


if __name__ == "__main__":
    random.seed(42)

    print("\n🐾 Pet Disease Prediction — Model Training Pipeline\n")

    # Step 1: Organize the dataset
    if not organize_dataset():
        print("❌ No valid classes found in the data directory.")
        print(f"   Please check: {DATA_DIR}")
        exit(1)

    # Step 2: Train the model
    success = train_model()

    if success:
        print("\n" + "=" * 60)
        print("✅ TRAINING COMPLETE!")
        print("   You can now start the API with: python -m uvicorn app.main:app --reload")
        print("=" * 60)
    else:
        print("\n❌ Training failed. Check the logs above for details.")
