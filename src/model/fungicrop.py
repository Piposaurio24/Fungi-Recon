"""Find the mushroom in a photo and crop to it, so the classifier sees the fungus, not the forest.

The bird project used a COCO detector, whose 80 classes include "bird". COCO has no
mushroom class, so this uses OWLv2, an open-vocabulary detector that finds objects
described in text. Fungi come in very different shapes (caps, brackets, jelly blobs,
balls on branches, cups, stars), so several prompts are asked and the best-scoring box
of any of them is kept.

Many fungi grow in clusters. The crop box is the union of the best box and every other
box scoring at least CLUSTER_SHARE of it, so a troop of small Mycena is not cut down to
one cap. The crop itself (a square with a margin, never larger than the photo) is the
same as the bird project's, in model/birdcrop.py.

If nothing scores MIN_SCORE, the whole photo is used.
"""

from __future__ import annotations

import torch
from PIL import Image

from model.birdcrop import crop  # noqa: F401  (re-exported: the square crop with margin)

MODEL = "google/owlv2-base-patch16-ensemble"
PROMPTS = [
    "a photo of a mushroom",
    "a photo of a fungus",
    "a photo of a bracket fungus on wood",
    "a photo of a jelly fungus",
    "a photo of a puffball",
    "a photo of a cup fungus",
]
MIN_SCORE = 0.15
CLUSTER_SHARE = 0.6


def load_detector(device: torch.device | str = "cpu"):
    from transformers import Owlv2ForObjectDetection, Owlv2Processor

    processor = Owlv2Processor.from_pretrained(MODEL)
    model = Owlv2ForObjectDetection.from_pretrained(MODEL).to(device).eval()
    return processor, model


def union_box(boxes: torch.Tensor, scores: torch.Tensor, share: float = CLUSTER_SHARE):
    """Union of the best box and those scoring at least `share` of it, as (x0, y0, x1, y1, best score)."""
    best = scores.max()
    keep = boxes[scores >= share * best]
    return (keep[:, 0].min().item(), keep[:, 1].min().item(), keep[:, 2].max().item(), keep[:, 3].max().item(),
            best.item())


@torch.no_grad()
def find_fungi(detector, images: list[Image.Image], device, cluster: bool = True):
    """Per image: (x0, y0, x1, y1, score) around the fungus (or cluster), or None."""
    processor, model = detector
    inputs = processor(text=[PROMPTS] * len(images), images=images, return_tensors="pt").to(device)
    with torch.autocast("cuda", dtype=torch.float16, enabled=torch.device(device).type == "cuda"):
        outputs = model(**inputs)
    # OWLv2 pads each image to a square; boxes are relative to that square.
    sizes = torch.tensor([[max(im.size)] * 2 for im in images], device=device)
    results = processor.post_process_grounded_object_detection(outputs, threshold=MIN_SCORE, target_sizes=sizes)
    found = []
    for im, r in zip(images, results):
        if len(r["scores"]) == 0:
            found.append(None)
            continue
        boxes = r["boxes"].float()
        w, h = im.size
        boxes[:, 0::2] = boxes[:, 0::2].clamp(0, w)
        boxes[:, 1::2] = boxes[:, 1::2].clamp(0, h)
        scores = r["scores"].float()
        if cluster:
            found.append(union_box(boxes, scores))
        else:
            i = scores.argmax()
            found.append((*boxes[i].tolist(), scores[i].item()))
    return found
