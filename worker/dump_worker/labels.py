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
    "mountains in the snow", "waterfall", "river", "canyon", "cliffs", "countryside", "farm", "vineyard", "castle", "church",
    "temple", "ruins", "lighthouse", "bridge", "harbor", "canal", "old town", "city skyline", "highway", "train ride",
    "train station", "subway", "airport", "airplane", "gas station", "hotel room", "library", "bookstore", "office", "classroom",
    "aquarium", "zoo", "theater", "stadium", "golf", "tennis", "bowling", "ice skating", "skiing", "playground", "greenhouse",
    "cemetery", "cave", "supermarket", "bakery", "ice cream", "fruit", "cake", "cooking", "wine", "casino", "arcade", "shops",
    "backyard", "staircase", "art gallery",
]


# tags that describe who is in a shot rather than where it was taken, which makes a poor name
PEOPLE_TAGS = {"selfies", "group photo", "portraits", "friends laughing"}


# A name has to pass three tests, because a wrong label is worse than none. On 48 made-up trips of real photos,
# 283 of 290 groups got a name that fits and 7 a wrong one. The kinds of places in those photos were known when
# the list above was written, so a place that isn't on it will do worse.
MIN_FIT = 0.20  # cosine similarity below which this CLIP model is guessing: right names there scored 0.21 and up...
TOP_FIT = 2  # ...the tag is among the 2 that fit the group best...
MIN_Z = 0.8  # ...and the group has clearly more of it than the rest of the dump
SMALL_GROUP_Z = 2.4  # averages of few photos are noisy, so the bar rises as 2.4 / sqrt(count)


class Tagger:
    """Scores photos against TAGS. Build one per process: encoding the tags takes about 2 s on a CPU."""

    def __init__(self, embedder, tags: list[str] = TAGS):
        self.tags = tags
        self.vecs = np.stack([embedder.text(f"a photo of {t}") for t in tags])
        self.nameable = np.array([t not in PEOPLE_TAGS for t in tags])

    def affinity(self, emb: np.ndarray) -> np.ndarray:
        """Raw photo-tag cosine similarity, (photos, tags)."""
        return emb @ self.vecs.T

    def zscores(self, emb: np.ndarray) -> np.ndarray:
        """Per-photo tag affinities, standardized across this dump: "more beach than the rest of the dump".

        Raw CLIP vectors mostly encode who is in the frame; these scores encode the setting, which
        is what a person means by "these look alike" when sorting a trip.
        """
        s = self.affinity(emb)
        return (s - s.mean(0)) / (s.std(0) + 1e-6)

    def _scores(self, z: np.ndarray, raw: np.ndarray) -> np.ndarray:
        """Mean z-score per tag for one group, or -inf where the tag fails a test."""
        mz = np.where(self.nameable, z.mean(0), -np.inf)
        fit = np.where(self.nameable, raw.mean(0), -np.inf)
        ok = np.zeros(len(mz), bool)
        ok[np.argsort(-fit)[:TOP_FIT]] = True
        ok &= fit >= MIN_FIT
        ok &= mz >= max(MIN_Z, SMALL_GROUP_Z / np.sqrt(len(z)))
        return np.where(ok, mz, -np.inf)

    def name_group(self, z: np.ndarray, raw: np.ndarray) -> str | None:
        """The tag a group has most of versus the whole dump, or None when nothing fits well."""
        s = self._scores(z, raw)
        j = int(s.argmax())
        return self.tags[j] if np.isfinite(s[j]) else None

    def name_groups(self, groups: list[tuple[np.ndarray, np.ndarray]]) -> list[str | None]:
        """Name several groups at once without repeats (Hungarian assignment on the scores), so a
        group named early can't take the tag that fits a later group better."""
        from scipy.optimize import linear_sum_assignment

        if not groups:
            return []
        s = np.stack([self._scores(z, raw) for z, raw in groups])
        rows, cols = linear_sum_assignment(-np.where(np.isfinite(s), s, -1e3))
        out: list[str | None] = [None] * len(groups)
        for r, c in zip(rows, cols):
            if np.isfinite(s[r, c]):
                out[r] = self.tags[c]
        return out
