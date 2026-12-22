"""Face detection (YuNet) + face embeddings (SFace), clustered into people.

Both models are OpenCV Zoo ONNX files (Apache 2.0), so there is no extra runtime and no
non-commercial license to worry about. Download with `python -m dump_worker models`.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np

YUNET_URL = "https://huggingface.co/opencv/face_detection_yunet/resolve/main/face_detection_yunet_2023mar.onnx"
SFACE_URL = "https://huggingface.co/opencv/face_recognition_sface/resolve/main/face_recognition_sface_2021dec.onnx"


@dataclass
class Face:
    box: list[float]  # x, y, w, h in pixels of the analyzed image
    score: float
    embedding: np.ndarray = field(repr=False)
    person: int = -1


class FaceAnalyzer:
    def __init__(self, model_dir: str | Path, score_threshold: float = 0.8, min_face: int = 32):
        model_dir = Path(model_dir)
        self.detector = cv2.FaceDetectorYN.create(
            str(model_dir / Path(YUNET_URL).name), "", (320, 320), score_threshold, 0.3, 5000
        )
        self.recognizer = cv2.FaceRecognizerSF.create(str(model_dir / Path(SFACE_URL).name), "")
        self.min_face = min_face

    def analyze(self, bgr: np.ndarray) -> list[Face]:
        h, w = bgr.shape[:2]
        self.detector.setInputSize((w, h))
        _, dets = self.detector.detect(bgr)
        faces: list[Face] = []
        for d in [] if dets is None else dets:
            if min(d[2], d[3]) < self.min_face:
                continue
            crop = self.recognizer.alignCrop(bgr, d)
            emb = self.recognizer.feature(crop).ravel().astype(np.float32)
            emb /= np.linalg.norm(emb) + 1e-9
            faces.append(Face(box=[float(v) for v in d[:4]], score=float(d[14]), embedding=emb))
        return faces


# Cosine cut-offs for SFace embeddings. Checked on 30 random dumps built from LFW (1 to 10 real
# people plus strangers, 50 identities): right number of people in all 30, pair precision 1.0.
LINK = 0.35  # average similarity to join two groups of faces
MERGE = 0.50  # similarity of two people's mean faces before they count as one person
ASSIGN = 0.35  # a leftover face joins a person if it is this close to their mean face...
MARGIN = 0.05  # ...and clearly closer than to anyone else


def _centroids(X: np.ndarray, labels: np.ndarray) -> tuple[list[int], np.ndarray]:
    ids = [int(i) for i in np.unique(labels) if i >= 0]
    C = np.stack([X[labels == i].mean(0) for i in ids]) if ids else np.zeros((0, X.shape[1]), X.dtype)
    return ids, C / (np.linalg.norm(C, axis=1, keepdims=True) + 1e-9)


def cluster_people(faces: list[Face], min_cluster_size: int = 3) -> int:
    """Label each face with a person id in place (-1 = unknown). Returns the number of people.

    Average-link clustering finds tight groups, groups whose mean faces agree are merged (the same
    friend laughing and in profile tends to split), then leftover faces join the person they
    clearly match. A face that matches nobody stays unknown rather than being guessed.
    """
    for f in faces:
        f.person = -1
    if len(faces) < min_cluster_size:
        return 0
    from sklearn.cluster import AgglomerativeClustering

    X = np.stack([f.embedding for f in faces])
    labels = AgglomerativeClustering(
        n_clusters=None, distance_threshold=1 - LINK, metric="cosine", linkage="average"
    ).fit_predict(X)
    sizes = np.bincount(labels)
    labels = np.where(sizes[labels] >= min_cluster_size, labels, -1)

    while True:
        ids, C = _centroids(X, labels)
        if len(ids) < 2:
            break
        sim = C @ C.T
        np.fill_diagonal(sim, -1)
        a, b = np.unravel_index(int(sim.argmax()), sim.shape)
        if sim[a, b] < MERGE:
            break
        labels[labels == ids[b]] = ids[a]

    if ids:
        sim = X @ C.T
        ranked = np.sort(sim, axis=1)[:, ::-1]
        for i in np.where(labels < 0)[0]:
            clear = len(ids) == 1 or ranked[i, 0] - ranked[i, 1] > MARGIN
            if ranked[i, 0] > ASSIGN and clear:
                labels[i] = ids[int(sim[i].argmax())]

    # renumber so person 0 is the person with the most faces
    found, counts = np.unique(labels[labels >= 0], return_counts=True)
    remap = {int(i): k for k, i in enumerate(found[np.argsort(-counts, kind="stable")])}
    for f, lab in zip(faces, labels):
        f.person = remap.get(int(lab), -1)
    return len(remap)


def person_centroids(faces: list[Face], n_people: int) -> np.ndarray:
    """Mean face per person (unit rows): how a name given to someone follows them across re-sorts."""
    if not n_people:
        return np.zeros((0, 128), np.float32)
    _, C = _centroids(np.stack([f.embedding for f in faces]), np.array([f.person for f in faces]))
    return C.astype(np.float32)
