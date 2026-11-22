import numpy as np

from ai.vision.parsing import crop, decompose_outfit_photo, regions_from_labels, skin_mask
from ai.vision.verification import AttributeCalibration, fuse


def _person():
    """Synthetic worn-outfit photo + its ATR label map (navy top, charcoal trousers, white shoes)."""
    H, W = 400, 240
    rgb = np.full((H, W, 3), (200, 205, 198), np.uint8)
    lab = np.zeros((H, W), np.int32)
    rgb[20:70, 95:145] = (190, 150, 120); lab[20:70, 95:145] = 11          # face
    rgb[75:200, 70:170] = (28, 37, 65); lab[75:200, 70:170] = 4            # upper clothes (navy)
    rgb[200:360, 80:160] = (54, 57, 61); lab[200:360, 80:160] = 6          # pants (charcoal)
    rgb[360:385, 78:115] = (247, 248, 250); lab[360:385, 78:115] = 9       # shoes
    rgb[360:385, 125:162] = (247, 248, 250); lab[360:385, 125:162] = 10
    return rgb, lab


class _FixedParser:  # test double for the SegFormer provider
    name, available = "fixed", True

    def __init__(self, labels):
        self.labels = labels

    def parse(self, rgb):
        return self.labels


def test_regions_and_colours_from_parsing():
    rgb, lab = _person()
    regions = {r.name: r for r in regions_from_labels(lab)}
    assert set(regions) == {"upper_clothes", "pants", "shoes"}
    assert regions["shoes"].slot == "footwear"
    assert skin_mask(lab).sum() == 50 * 50
    _, res = decompose_outfit_photo(rgb, _FixedParser(lab))
    names = {r.name: c.colors[0].name for r, c in res}
    assert names["upper_clothes"] in {"navy", "midnight", "indigo"}
    assert names["pants"] in {"charcoal", "graphite"}
    assert names["shoes"] in {"optic white", "off-white"}
    assert all(c.mask_method == "human_parsing" for _, c in res)
    c = crop(rgb, regions["pants"])
    assert c.shape[0] > 150 and (c[0, 0] == 245).all()


def test_fuse_agreement_and_disagreement():
    v, conf, agree = fuse("leather", 0.7, {"leather": 0.8, "suede": 0.1, "cotton": 0.1})
    assert v == "leather" and agree and conf > 0.7
    v2, conf2, agree2 = fuse("leather", 0.6, {"leather": 0.05, "suede": 0.9, "cotton": 0.05})
    assert not agree2 and (v2 == "suede" or conf2 < 0.6)


def test_attribute_calibration_from_correction_logs():
    rng = np.random.default_rng(0)
    rows = []
    for _ in range(400):  # the LLM says 0.9 for material but is right only ~55 % of the time
        rows.append(("material", 0.9, bool(rng.random() > 0.55)))
        rows.append(("pattern", 0.9, bool(rng.random() > 0.95)))
    cal = AttributeCalibration().fit(rows)
    assert cal.apply("material", 0.9) < 0.65
    assert cal.apply("pattern", 0.9) > 0.85
    assert cal.apply("collar", 0.9) == 0.9  # no data → unchanged
    assert AttributeCalibration.from_dict(cal.to_dict()).apply("material", 0.9) == cal.apply("material", 0.9)
