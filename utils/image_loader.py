from PIL import Image
import os

def load_images(folder):
    images = []
    filenames = []
    for fname in os.listdir(folder):
        if fname.lower().endswith((".jpg", ".png", ".jpeg")):
            try:
                img = Image.open(os.path.join(folder, fname)).convert("RGB")
                images.append(img)
                filenames.append(fname)
            except:
                pass
    return images, filenames
