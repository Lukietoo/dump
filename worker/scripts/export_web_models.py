"""Make the small models the browser version sorts with.

    python scripts/export_web_models.py ../web/public/models

CLIP is TinyCLIP (MIT license, huggingface.co/wkcn), exported to ONNX as one image and one text model and
stored as 8-bit weights. The face models are the same OpenCV ones the worker uses, SFace in its 8-bit version.
Needs `pip install onnx onnxruntime onnxscript transformers` on top of requirements.txt.
"""
from __future__ import annotations

import argparse
import json
import tempfile
import urllib.request
from pathlib import Path

import numpy as np
import onnx
import torch
from onnxruntime.quantization import QuantType, quantize_dynamic
from transformers import CLIPModel, CLIPTokenizerFast

CLIP = "wkcn/TinyCLIP-ViT-8M-16-Text-3M-YFCC15M"
FIND_FACES = "https://huggingface.co/opencv/face_detection_yunet/resolve/main/face_detection_yunet_2023mar.onnx"
TELL_FACES = "https://huggingface.co/opencv/face_recognition_sface/resolve/main/face_recognition_sface_2021dec_int8.onnx"


class ImageTower(torch.nn.Module):
    def __init__(self, m: CLIPModel):
        super().__init__()
        self.vision, self.proj = m.vision_model, m.visual_projection

    def forward(self, pixels):
        v = self.proj(self.vision(pixel_values=pixels).pooler_output)
        return v / v.norm(dim=-1, keepdim=True)


class TextTower(torch.nn.Module):
    def __init__(self, m: CLIPModel):
        super().__init__()
        self.text, self.proj = m.text_model, m.text_projection

    def forward(self, tokens):
        v = self.proj(self.text(input_ids=tokens).pooler_output)
        return v / v.norm(dim=-1, keepdim=True)


def export(tower: torch.nn.Module, example: torch.Tensor, name: str, out: Path) -> None:
    with tempfile.TemporaryDirectory() as tmp:
        full = Path(tmp) / "full.onnx"
        torch.onnx.export(tower, (example,), str(full), input_names=[name], output_names=["vec"],
                          dynamic_axes={name: {0: "n"}, "vec": {0: "n"}}, opset_version=17, dynamo=False)
        quantize_dynamic(str(full), str(out), weight_type=QuantType.QUInt8, op_types_to_quantize=["MatMul", "Gemm", "Gather"])


def tidy(path: Path) -> None:
    """Older models list their weights as inputs too, which stops the runtime from optimizing and fills the console with warnings."""
    model = onnx.load(str(path))
    weights = {w.name for w in model.graph.initializer}
    inputs = [i for i in model.graph.input if i.name not in weights]
    del model.graph.input[:]
    model.graph.input.extend(inputs)
    onnx.save(model, str(path))


def save_tags(m: CLIPModel, tok: CLIPTokenizerFast, out: Path) -> None:
    """The vectors that name groups, worked out once: one signed byte per number, base64."""
    import base64
    import sys

    sys.path.insert(0, str(Path(__file__).parents[1]))
    from dump_worker.labels import PEOPLE_TAGS, TAGS

    ids = tok([f"a photo of {t}" for t in TAGS], padding="max_length", max_length=77, return_tensors="pt")["input_ids"]
    vecs = TextTower(m)(ids).numpy()
    small = np.round(vecs / np.abs(vecs).max(1, keepdims=True) * 127).astype(np.int8)
    out.write_text(json.dumps({"names": TAGS, "people": sorted(PEOPLE_TAGS), "dim": vecs.shape[1],
                               "vecs": base64.b64encode(small.tobytes()).decode()}, separators=(",", ":")))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("dest", type=Path)
    ap.add_argument("--clip", default=CLIP, help="a TinyCLIP checkpoint, by name or as a folder")
    args = ap.parse_args()
    args.dest.mkdir(parents=True, exist_ok=True)
    m, tok = CLIPModel.from_pretrained(args.clip).eval(), CLIPTokenizerFast.from_pretrained(args.clip)
    with torch.no_grad():
        export(ImageTower(m), torch.zeros(1, 3, 224, 224), "pixels", args.dest / "clip-image.onnx")
        export(TextTower(m), torch.zeros(1, 77, dtype=torch.long), "tokens", args.dest / "clip-text.onnx")
        save_tags(m, tok, args.dest / "tags.json")
    merges = json.loads(tok.backend_tokenizer.to_str())["model"]["merges"]
    (args.dest / "clip-merges.txt").write_text("\n".join(x if isinstance(x, str) else " ".join(x) for x in merges))
    for name, url in (("face-find.onnx", FIND_FACES), ("face-tell.onnx", TELL_FACES)):
        urllib.request.urlretrieve(url, args.dest / name)
        tidy(args.dest / name)
    for f in sorted(args.dest.iterdir()):
        print(f"{f.stat().st_size / 1e6:6.2f} MB  {f.name}")


if __name__ == "__main__":
    main()
