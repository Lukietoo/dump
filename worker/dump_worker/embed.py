"""CLIP image and text embeddings (open_clip).

torch and open_clip are imported only when a ClipEmbedder is made, so `search`, the static
export and the tests work without them (torch alone is several GB).
"""
from __future__ import annotations

import numpy as np
from PIL import Image

DEFAULT_MODEL = "ViT-B-32"
DEFAULT_PRETRAINED = "laion2b_s34b_b79k"


class ClipEmbedder:
    """Wraps an open_clip model. Outputs are L2-normalized float32 rows."""

    def __init__(self, model: str = DEFAULT_MODEL, pretrained: str = DEFAULT_PRETRAINED, device: str | None = None):
        import open_clip
        import torch

        self.torch = torch
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.model, _, self.preprocess = open_clip.create_model_and_transforms(
            model, pretrained=pretrained, device=self.device
        )
        self.model.eval()
        self.tokenizer = open_clip.get_tokenizer(model)

    def images(self, imgs: list[Image.Image], batch_size: int = 32) -> np.ndarray:
        torch, out = self.torch, []
        with torch.no_grad():
            for i in range(0, len(imgs), batch_size):
                batch = torch.stack([self.preprocess(im) for im in imgs[i : i + batch_size]]).to(self.device)
                feats = self.model.encode_image(batch)
                out.append(torch.nn.functional.normalize(feats, dim=-1).cpu().numpy())
        if not out:
            return np.zeros((0, self.dim), np.float32)
        return np.concatenate(out).astype(np.float32)

    def text(self, query: str) -> np.ndarray:
        torch = self.torch
        with torch.no_grad():
            tokens = self.tokenizer([query]).to(self.device)
            feats = self.model.encode_text(tokens)
            return torch.nn.functional.normalize(feats, dim=-1)[0].cpu().numpy().astype(np.float32)

    @property
    def dim(self) -> int:
        return int(self.model.visual.output_dim)


# Cut-offs for this CLIP model. On 18 test searches of the demo set, a fixed "top 12" was right 81% of
# the time and always showed 12 photos, even for "giraffe". These are right 91%, find more of the
# matching photos (73% vs 60%), and show nothing for things that aren't there.
MIN_BEST = 0.23
WITHIN = 0.06


def search(query_vec: np.ndarray, image_vecs: np.ndarray, min_best: float = MIN_BEST, within: float = WITHIN) -> list[tuple[int, float]]:
    """Photos matching a text query vector, best first. Empty when nothing really matches."""
    if len(image_vecs) == 0:
        return []
    scores = image_vecs @ query_vec
    best = float(scores.max())
    if best < min_best:
        return []
    order = np.argsort(-scores, kind="stable")
    return [(int(i), float(scores[i])) for i in order if scores[i] >= best - within]
