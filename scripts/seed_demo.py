"""
Seed a DEMO account through the public API (for UI development and screenshots).

The wardrobe images are flat colour silhouettes generated here — clearly
synthetic product shots. Garment types are passed as user hints (exactly what a
user does in the UI when no vision model is configured). Nothing is written to
the database directly, so every value goes through the real pipeline.

    python scripts/seed_demo.py --api http://localhost:8000 --email demo@example.com
"""
from __future__ import annotations

import argparse
import io
import json

import cv2
import httpx
import numpy as np
from PIL import Image

WARDROBE = [
    ("leather_jacket", "#141414"), ("overshirt", "#5d6236"), ("t_shirt", "#f7f8fa"), ("t_shirt", "#141414"),
    ("t_shirt", "#a7a9ac"), ("crewneck_sweater", "#ece3cf"), ("oxford_shirt", "#b8cfe6"), ("mock_neck", "#141414"),
    ("jeans", "#2d3c55"), ("jeans", "#141414"), ("chinos", "#bdb29e"), ("tailored_trousers", "#36393d"),
    ("white_sneakers", "#f7f8fa"), ("chelsea_boots", "#141414"), ("loafers", "#3b2a20"), ("watch_metal", "#c9cbcd"),
]


def silhouette(hex_color: str, sub: str) -> bytes:
    rgb = tuple(int(hex_color[i:i + 2], 16) for i in (1, 3, 5))
    bg = 244 if sum(rgb) < 560 else 72
    img = np.full((480, 400, 3), bg, np.uint8)
    if sub in ("jeans", "chinos", "tailored_trousers"):
        pts = [[130, 60], [270, 60], [290, 430], [215, 430], [200, 170], [185, 430], [110, 430]]
    elif sub in ("white_sneakers", "chelsea_boots", "loafers"):
        pts = [[90, 300], [200, 280], [320, 320], [320, 370], [80, 370]]
    elif sub.startswith("watch"):
        cv2.circle(img, (200, 240), 70, rgb, 18)
        pts = None
    else:
        pts = [[140, 70], [260, 70], [350, 150], [310, 190], [300, 420], [100, 420], [90, 190], [50, 150]]
    if pts:
        cv2.fillPoly(img, [np.array(pts)], rgb)
    buf = io.BytesIO()
    Image.fromarray(img).save(buf, "PNG")
    return buf.getvalue()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--api", default="http://localhost:8000")
    ap.add_argument("--email", default="demo@example.com")
    ap.add_argument("--password", default="demo-password-please-change")
    a = ap.parse_args()
    c = httpx.Client(base_url=f"{a.api}/api/v1", timeout=60)
    r = c.post("/auth/register", json={"email": a.email, "password": a.password, "display_name": "Aranya Ghosh",
                                       "age": 24, "gender": "male"})
    if r.status_code == 409:
        r = c.post("/auth/login", data={"username": a.email, "password": a.password})
    r.raise_for_status()
    c.headers["Authorization"] = f"Bearer {r.json()['access_token']}"
    c.put("/dna/style", json={"aesthetics": ["modern_minimal", "quiet_luxury", "smart_casual"],
                              "fits": ["regular", "slim"], "avoid_fits": ["oversized"],
                              "footwear": ["white_sneakers", "chelsea_boots", "loafers"]}).raise_for_status()
    ids = []
    for sub, col in WARDROBE:
        d = c.post("/garments/analyze", files={"image": (f"{sub}.png", silhouette(col, sub), "image/png")},
                   data={"hints": json.dumps({"subcategory": sub})}).json()
        if d.get("garment"):
            ids.append(c.post("/wardrobe", json={"garment": d["garment"], "draft_id": d["draft_id"]}).json()["id"])
    print(json.dumps({"token": c.headers["Authorization"][7:], "wardrobe_ids": ids}))


if __name__ == "__main__":
    main()
