import os
from pathlib import Path
from PIL import Image
import numpy as np
import streamlit as st
from facenet_pytorch import MTCNN  # CPU-friendly face detector

@st.cache_data
def crop_faces_from_images(images, filenames, cache_dir="cache/faces"):
    """
    Crop all faces from a list of PIL images using MTCNN.
    Saves cropped faces to cache_dir to avoid re-processing.
    
    Returns:
        cropped_faces: list of PIL Images of faces
        cropped_filenames: list of corresponding original filenames
        face_indices: list of face index per image (0-based)
    """
    os.makedirs(cache_dir, exist_ok=True)
    cropped_faces = []
    cropped_filenames = []
    face_indices = []

    mtcnn = MTCNN(keep_all=True, device="cpu")  # CPU only
    progress = st.progress(0, text="Cropping faces...")

    for i, (img, fname) in enumerate(zip(images, filenames)):
        try:
            boxes, _ = mtcnn.detect(img)
            if boxes is not None and len(boxes) > 0:
                for idx, (x1, y1, x2, y2) in enumerate(boxes):
                    cache_path = os.path.join(cache_dir, f"{fname}_face{idx}.jpg")
                    if os.path.exists(cache_path):
                        face_img = Image.open(cache_path).convert("RGB")
                    else:
                        face_img = img.crop((int(x1), int(y1), int(x2), int(y2)))
                        face_img.save(cache_path)
                    cropped_faces.append(face_img)
                    cropped_filenames.append(fname)
                    face_indices.append(idx)
        except Exception as e:
            st.warning(f"Could not crop {fname}: {e}")

        progress.progress((i + 1) / len(images), text=f"Processed {i+1}/{len(images)}")
    return cropped_faces, cropped_filenames, face_indices
    
