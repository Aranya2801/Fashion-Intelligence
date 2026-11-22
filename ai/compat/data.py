"""
Polyvore Outfits loader (Vasileva et al. 2018 release; "nondisjoint" or "disjoint").

Expected layout (as distributed by the authors):

    <root>/polyvore_item_metadata.json         {item_id: {"semantic_category", "title", "url_name", ...}}
    <root>/<split>/train.json | valid.json | test.json
                                               [{"set_id", "items": [{"item_id", "index"}, ...]}]
    <root>/<split>/compatibility_{valid,test}.txt   "label setid_idx setid_idx ..."
    <root>/<split>/fill_in_blank_{valid,test}.json  [{"question": [...], "answers": [...], "blank_position"}]
    <root>/item_colors.json   (optional; produced by scripts/precompute_polyvore_colors.py)

The dataset is NOT redistributed here; see docs/methodology/neural-compatibility.md.
"""
from __future__ import annotations

import json
import random
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from ai.compat.features import POLYVORE_TYPE, TYPE_INDEX, color_vector, text_vector


@dataclass
class Item:
    item_id: str
    slot: str
    text: np.ndarray
    col: np.ndarray
    typ: int


class PolyvoreOutfits:
    def __init__(self, root: str | Path, split: str = "nondisjoint", max_items_per_outfit: int = 8):
        self.root = Path(root)
        self.split = split
        meta = json.loads((self.root / "polyvore_item_metadata.json").read_text())
        colors_path = self.root / "item_colors.json"
        colors = json.loads(colors_path.read_text()) if colors_path.exists() else {}
        self.items: dict[str, Item] = {}
        for iid, m in meta.items():
            slot = POLYVORE_TYPE.get(m.get("semantic_category", ""))
            if slot is None:
                continue
            title = " ".join(x for x in (m.get("title"), m.get("url_name"), m.get("description", "")[:80]) if x)
            self.items[iid] = Item(iid, slot, text_vector(title), color_vector(colors.get(iid)), TYPE_INDEX[slot])
        self.by_type: dict[int, list[str]] = {}
        for it in self.items.values():
            self.by_type.setdefault(it.typ, []).append(it.item_id)
        self.outfits: dict[str, dict[str, list[str]]] = {}
        self.index: dict[str, dict[str, str]] = {}  # split -> "setid_idx" -> item_id
        for part in ("train", "valid", "test"):
            p = self.root / split / f"{part}.json"
            if not p.exists():
                continue
            sets = json.loads(p.read_text())
            self.outfits[part] = {}
            self.index[part] = {}
            for s in sets:
                ids = [x["item_id"] for x in s["items"] if x["item_id"] in self.items][:max_items_per_outfit]
                for x in s["items"]:
                    self.index[part][f"{s['set_id']}_{x['index']}"] = x["item_id"]
                if len(ids) >= 2:
                    self.outfits[part][s["set_id"]] = ids

    def triplets(self, part: str = "train", rng: random.Random | None = None):
        """Yield (anchor, positive, negative) item ids; negative shares the positive's type."""
        rng = rng or random.Random(0)
        sets = list(self.outfits[part].values())
        rng.shuffle(sets)
        for ids in sets:
            a, p = rng.sample(ids, 2)
            tp = self.items[p].typ
            n = rng.choice(self.by_type[tp])
            if n in ids:
                continue
            yield a, p, n

    def compatibility_questions(self, part: str = "valid"):
        f = self.root / self.split / f"compatibility_{part}.txt"
        for line in f.read_text().splitlines():
            toks = line.split()
            ids = [self.index[part].get(t) for t in toks[1:]]
            ids = [i for i in ids if i in self.items]
            if len(ids) >= 2:
                yield int(toks[0]), ids

    def fitb_questions(self, part: str = "valid"):
        f = self.root / self.split / f"fill_in_blank_{part}.json"
        for q in json.loads(f.read_text()):
            ctx = [self.index[part].get(t) for t in q["question"]]
            ans = [self.index[part].get(t) for t in q["answers"]]
            ctx = [i for i in ctx if i in self.items]
            if ctx and all(a in self.items for a in ans):
                yield ctx, ans  # answers[0] is correct by dataset convention


def write_fixture(root: Path, n_outfits: int = 160, seed: int = 0) -> None:
    """
    TEST FIXTURE ONLY — writes a tiny dataset in Polyvore format with a planted,
    learnable rule (items in an outfit share a 'palette' word and colour family).
    Used by unit tests to verify the training pipeline end-to-end; never used to
    produce a model for recommendations.
    """
    rng = random.Random(seed)
    palettes = {"noir": (15, 0, 0), "sand": (75, 5, 20), "navy": (22, 5, -25), "olive": (40, -10, 20)}
    cats = ["tops", "bottoms", "shoes", "outerwear", "bags"]
    meta, outfits = {}, []
    k = 0
    for s in range(n_outfits):
        pal = rng.choice(list(palettes))
        items = []
        for idx, c in enumerate(rng.sample(cats, 4), start=1):
            iid = f"i{k}"
            k += 1
            meta[iid] = {"semantic_category": c, "title": f"{pal} {c} item style{rng.randint(0, 9)}"}
            items.append({"item_id": iid, "index": idx})
        outfits.append({"set_id": f"s{s}", "items": items})
    split = root / "nondisjoint"
    split.mkdir(parents=True, exist_ok=True)
    (root / "polyvore_item_metadata.json").write_text(json.dumps(meta))
    n_tr = int(0.75 * n_outfits)
    (split / "train.json").write_text(json.dumps(outfits[:n_tr]))
    (split / "valid.json").write_text(json.dumps(outfits[n_tr:]))
    lines = []
    for o in outfits[n_tr:]:
        good = " ".join(f"{o['set_id']}_{x['index']}" for x in o["items"])
        lines.append(f"1 {good}")
        other = rng.choice(outfits[n_tr:])
        bad = [f"{o['set_id']}_{o['items'][0]['index']}", f"{o['set_id']}_{o['items'][1]['index']}"] + \
              [f"{other['set_id']}_{x['index']}" for x in other["items"][2:]]
        lines.append(f"0 {' '.join(bad)}")
    (split / "compatibility_valid.txt").write_text("\n".join(lines))
    colors = {iid: list(palettes[m["title"].split()[0]]) for iid, m in meta.items()}
    (root / "item_colors.json").write_text(json.dumps(colors))
