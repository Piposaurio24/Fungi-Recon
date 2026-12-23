"""Data for the browser app's accuracy check (web/check/accuracy.mjs).

Writes runs/web/<split>_photos.json: path, class index, latitude, month and observation of each photo, and
runs/web/<split>_reference.json: the logits the Python model (app/model.pt) gives the first --reference
photos, so the JavaScript pipeline can be compared number by number.

Usage: python src/web/make_check_data.py [--split test] [--reference 40]
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import pandas as pd
import torch
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from model.finetune_bioclip import eval_transform  # noqa: E402
from paths import IMAGES_DIR, ROOT, RUNS, SPLITS_CSV  # noqa: E402
from web.export_onnx import Classifier  # noqa: E402


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--split", default="test")
    p.add_argument("--reference", type=int, default=40)
    args = p.parse_args()
    out = RUNS / "web"
    out.mkdir(parents=True, exist_ok=True)

    ckpt = torch.load(ROOT / "app" / "model.pt", map_location="cpu", weights_only=False)
    index = {t: i for i, t in enumerate(ckpt["classes"])}
    frame = pd.read_csv(SPLITS_CSV).query("split == @args.split").reset_index(drop=True)
    photos = [{"path": str(IMAGES_DIR / r.path).replace("\\", "/"), "label": index[r.taxon_id],
               "lat": None if pd.isna(r.lat) else float(r.lat), "month": None if pd.isna(r.month) else int(r.month),
               "observation": int(r.observation_id)} for r in frame.itertuples()]
    (out / f"{args.split}_photos.json").write_text(json.dumps(photos), encoding="utf-8")

    model = Classifier(ckpt).eval()
    transform = eval_transform(ckpt["img_size"])
    ref = []
    with torch.no_grad():
        for ph in photos[: args.reference]:
            image = Image.open(ph["path"]).convert("RGB")
            image.thumbnail((500, 500))  # what the app does; the training photos are already this size
            ref.append({"path": ph["path"], "logits": model(transform(image)[None])[0].tolist()})
    (out / f"{args.split}_reference.json").write_text(json.dumps(ref), encoding="utf-8")
    print(f"{len(photos)} photos, {len(ref)} references -> {out}")


if __name__ == "__main__":
    main()
