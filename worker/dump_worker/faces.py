"""Face detection (YuNet) + face embeddings (SFace), clustered into people with HDBSCAN.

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


def cluster_people(faces: list[Face], min_cluster_size: int = 3) -> int:
    """Label each face with a person id in place (-1 = unknown). Returns the number of people.

    Embeddings are unit vectors, so euclidean distance ranks the same as cosine.
    """
    if len(faces) < min_cluster_size:
        return 0
    from sklearn.cluster import HDBSCAN

    X = np.stack([f.embedding for f in faces])
    labels = HDBSCAN(min_cluster_size=min_cluster_size, min_samples=2).fit_predict(X)
    # renumber so person 0 is the person with the most faces
    ids, counts = np.unique(labels[labels >= 0], return_counts=True)
    remap = {int(i): k for k, i in enumerate(ids[np.argsort(-counts)])}
    for f, lab in zip(faces, labels):
        f.person = remap.get(int(lab), -1)
    return len(remap)
