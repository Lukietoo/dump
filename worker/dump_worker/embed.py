"""CLIP image and text embeddings (open_clip)."""
from __future__ import annotations

import numpy as np
import torch
from PIL import Image

DEFAULT_MODEL = "ViT-B-32"
DEFAULT_PRETRAINED = "laion2b_s34b_b79k"


class ClipEmbedder:
    """Wraps an open_clip model. Outputs are L2-normalized float32 rows."""

    def __init__(self, model: str = DEFAULT_MODEL, pretrained: str = DEFAULT_PRETRAINED, device: str | None = None):
        import open_clip

        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.model, _, self.preprocess = open_clip.create_model_and_transforms(
            model, pretrained=pretrained, device=self.device
        )
        self.model.eval()
        self.tokenizer = open_clip.get_tokenizer(model)

    @torch.no_grad()
    def images(self, imgs: list[Image.Image], batch_size: int = 32) -> np.ndarray:
        out = []
        for i in range(0, len(imgs), batch_size):
            batch = torch.stack([self.preprocess(im) for im in imgs[i : i + batch_size]]).to(self.device)
            feats = self.model.encode_image(batch)
            out.append(torch.nn.functional.normalize(feats, dim=-1).cpu().numpy())
        if not out:
            return np.zeros((0, self.dim), np.float32)
        return np.concatenate(out).astype(np.float32)

    @torch.no_grad()
    def text(self, query: str) -> np.ndarray:
        tokens = self.tokenizer([query]).to(self.device)
        feats = self.model.encode_text(tokens)
        return torch.nn.functional.normalize(feats, dim=-1)[0].cpu().numpy().astype(np.float32)

    @property
    def dim(self) -> int:
        return int(self.model.visual.output_dim)


def search(query_vec: np.ndarray, image_vecs: np.ndarray, top_k: int = 20) -> list[tuple[int, float]]:
    """Cosine ranking of photos against a text query vector."""
    if len(image_vecs) == 0:
        return []
    scores = image_vecs @ query_vec
    order = np.argsort(-scores)[:top_k]
    return [(int(i), float(scores[i])) for i in order]
