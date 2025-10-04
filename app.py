import streamlit as st
from pathlib import Path
from utils.image_loader import load_images
from utils.face_cropper import crop_faces_from_images
from utils.clip_matcher import ClipMatcher

st.set_page_config(layout="wide", page_title="Person of Interest")
st.title("🕵️ Person of Interest — Text → Faces")
st.write("Enter a textual description; the app returns faces that best match the text using CLIP.")

description = st.text_input("Describe the person", placeholder="e.g., smiling woman with glasses")
top_k = st.slider("Number of matches (K)", 1, 10, 5)
data_dir = st.text_input("Images folder", value="data/")
use_cache = st.checkbox("Use cached faces", value=True)

if st.button("Search"):
    if not description.strip():
        st.warning("Please enter a description.")
        st.stop()

    data_path = Path(data_dir)
    if not data_path.exists():
        st.error(f"Images folder not found: {data_path}")
        st.stop()

    with st.spinner("Loading images..."):
        images, filenames = load_images(str(data_path))
    st.success(f"Loaded {len(images)} images from {data_dir}.")

    with st.spinner("Cropping faces..."):
        cropped_faces, cropped_filenames, face_indices = crop_faces_from_images(
            images, filenames, cache_dir="cache/faces"
        )

    if len(cropped_faces) == 0:
        st.info("No faces detected in the dataset.")
        st.stop()

    matcher = ClipMatcher(device="cpu")
    face_data_list = [
        {"image": img, "source_filename": fname, "face_idx": idx}
        for img, fname, idx in zip(cropped_faces, cropped_filenames, face_indices)
    ]

    with st.spinner("Matching faces with description..."):
        matches = matcher.search(description, face_data_list, k=top_k)

    st.success(f"Top {top_k} matches for: '{description}'")

    # Display matches in a grid
    cols = st.columns(min(5, top_k))
    for i, match in enumerate(matches):
        col = cols[i % len(cols)]
        caption = f"{match['source_filename']} (face#{match['face_idx']}) — score: {match['score']:.4f}"
        col.image(match["image"], caption=caption, use_column_width=True)
