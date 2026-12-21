"""Name things automatically: CLIP zero-shot tags for map regions and moments."""
from __future__ import annotations

import numpy as np

TAGS = [
    "beach", "ocean waves", "sunset", "sunrise", "mountains", "hiking trail", "forest", "lake", "desert", "snow",
    "city street", "skyline at night", "road trip", "car ride", "boat", "pool", "camping", "campfire",
    "cabin", "living room", "kitchen", "bedroom", "dinner", "breakfast", "brunch", "coffee", "tacos", "pizza", "sushi",
    "dessert", "drinks", "bar", "restaurant", "house party", "concert", "dance floor", "festival", "birthday",
    "graduation", "wedding", "museum", "shopping", "street food", "selfies", "group photo", "portraits", "friends laughing",
    "pets", "dog", "cat", "flowers", "garden", "park", "sports game", "gym", "games night", "movie night", "rainy day",
    "neon lights", "string lights", "fireworks", "ferris wheel", "amusement park", "rooftop", "picnic", "farmers market",
]


class Tagger:
    def __init__(self, embedder, tags: list[str] = TAGS):
        self.tags = tags
        self.vecs = np.stack([embedder.text(f"a photo of {t}") for t in tags])

    def name(self, emb: np.ndarray, exclude: set[str] | None = None) -> str:
        """Best tag for a set of photo embeddings (their mean direction)."""
        v = emb.mean(0)
        v = v / (np.linalg.norm(v) + 1e-9)
        order = np.argsort(-(self.vecs @ v))
        for i in order:
            if not exclude or self.tags[i] not in exclude:
                return self.tags[i]
        return self.tags[order[0]]
