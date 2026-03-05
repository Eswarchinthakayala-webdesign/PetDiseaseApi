"""
Utility functions for file handling, validation, and image processing.
"""

import os
import uuid
import shutil
from fastapi import UploadFile

ALLOWED_EXTENSIONS = {"jpg", "jpeg", "png", "webp"}
UPLOAD_DIR = os.getenv("UPLOAD_DIR", "uploads")

# Maximum file size: 10 MB
MAX_FILE_SIZE = 10 * 1024 * 1024

# Automatically create uploads folder if not present
os.makedirs(UPLOAD_DIR, exist_ok=True)


def is_allowed_file(filename: str) -> bool:
    """Check if the uploaded file has an allowed image extension."""
    if not filename or "." not in filename:
        return False
    ext = filename.rsplit(".", 1)[1].lower()
    return ext in ALLOWED_EXTENSIONS


def save_upload_file(upload_file: UploadFile) -> str:
    """
    Save the uploaded file to the local disk temporarily and return the file path.
    Generates a unique filename to avoid collisions.
    """
    ext = upload_file.filename.rsplit(".", 1)[1].lower() if "." in upload_file.filename else "jpg"
    unique_filename = f"{uuid.uuid4().hex}.{ext}"
    file_path = os.path.join(UPLOAD_DIR, unique_filename)

    with open(file_path, "wb") as buffer:
        shutil.copyfileobj(upload_file.file, buffer)

    return file_path


def cleanup_file(file_path: str) -> bool:
    """
    Safely remove a temporary file. Returns True if successful.
    """
    if file_path and os.path.exists(file_path):
        try:
            os.remove(file_path)
            return True
        except OSError:
            return False
    return False


def get_file_size(upload_file: UploadFile) -> int:
    """
    Get the size of an uploaded file in bytes.
    """
    upload_file.file.seek(0, 2)  # Seek to end
    size = upload_file.file.tell()
    upload_file.file.seek(0)  # Reset to start
    return size
