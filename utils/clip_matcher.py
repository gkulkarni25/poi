import torch
import clip
from PIL import Image

class ClipMatcher:
    def __init__(self, device="cpu"):
        self.device = device
        self.model, self.preprocess = clip.load("ViT-B/32", device=device)

    def search(self, description, face_data_list, k=5):
        """
        face_data_list: [{"image": PIL.Image, "source_filename": str, "face_idx": int}, ...]
        Returns top-k matches with scores
        """
        text_tokens = clip.tokenize([description]).to(self.device)

        # Encode faces
        images = torch.stack([self.preprocess(fd["image"]).to(self.device) for fd in face_data_list])
        with torch.no_grad():
            image_features = self.model.encode_image(images)
            text_features = self.model.encode_text(text_tokens)
            image_features /= image_features.norm(dim=-1, keepdim=True)
            text_features /= text_features.norm(dim=-1, keepdim=True)
            similarity = (image_features @ text_features.T).squeeze()

        top_k_idx = similarity.topk(k).indices.tolist()
        return [
            {
                "image": face_data_list[i]["image"],
                "source_filename": face_data_list[i]["source_filename"],
                "face_idx": face_data_list[i]["face_idx"],
                "score": similarity[i].item()
            }
            for i in top_k_idx
        ]
