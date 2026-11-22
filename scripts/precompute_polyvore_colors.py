"""
Precompute the dominant CIELAB colour of every Polyvore item image with ARANYA's
own garment-colour pipeline, so the neural compatibility model sees the same
colour signal at training time as ARANYA measures at inference time.

    python scripts/precompute_polyvore_colors.py --data /path/to/polyvore_outfits --workers 8
Writes <data>/item_colors.json  {item_id: [L, a, b]}.
"""
from __future__ import annotations

import argparse
import json
import sys
from multiprocessing import Pool
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def _one(path: str):
    import numpy as np
    from PIL import Image

    from ai.vision.garment_color import analyse_garment_colors

    try:
        rgb = np.asarray(Image.open(path).convert("RGB"))
        return Path(path).stem, list(analyse_garment_colors(rgb).colors[0].lab)
    except Exception:
        return Path(path).stem, None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--workers", type=int, default=4)
    a = ap.parse_args()
    imgs = sorted(str(p) for p in (Path(a.data) / "images").glob("*.jpg"))
    out = {}
    with Pool(a.workers) as pool:
        for k, (iid, lab) in enumerate(pool.imap_unordered(_one, imgs, chunksize=64)):
            if lab:
                out[iid] = [round(x, 2) for x in lab]
            if k % 5000 == 0:
                print(f"{k}/{len(imgs)}", flush=True)
    (Path(a.data) / "item_colors.json").write_text(json.dumps(out))
    print(f"wrote {len(out)} colours")


if __name__ == "__main__":
    main()
