import numpy as np
import pytest

from ai.vision.color_science import (
    delta_e_2000,
    hex_to_lab,
    ita_category,
    ita_degrees,
    lab_to_hex,
    rgb_to_lab,
    shades_of_gray,
)

# Reference pairs from Sharma, Wu & Dalal (2005), Table 1.
SHARMA = [
    ((50.0, 2.6772, -79.7751), (50.0, 0.0, -82.7485), 2.0425),
    ((50.0, 3.1571, -77.2803), (50.0, 0.0, -82.7485), 2.8615),
    ((50.0, 0.0, 0.0), (50.0, -1.0, 2.0), 2.3669),
    ((50.0, 2.5, 0.0), (73.0, 25.0, -18.0), 27.1492),
    ((60.2574, -34.0099, 36.2677), (60.4626, -34.1751, 39.4387), 1.2644),
    ((22.7233, 20.0904, -46.6940), (23.0331, 14.9730, -42.5619), 2.0373),
]


@pytest.mark.parametrize("a,b,expected", SHARMA)
def test_ciede2000_reference(a, b, expected):
    assert delta_e_2000(np.array(a), np.array(b)) == pytest.approx(expected, abs=1e-4)


def test_ciede2000_symmetric_and_zero():
    a, b = np.array([40.0, 10.0, -5.0]), np.array([55.0, -3.0, 20.0])
    assert delta_e_2000(a, b) == pytest.approx(delta_e_2000(b, a))
    assert delta_e_2000(a, a) == pytest.approx(0.0)


def test_lab_roundtrip():
    for h in ["#111111", "#f7f8fa", "#b08350", "#1f4fb4", "#c1272d"]:
        assert lab_to_hex(hex_to_lab(h)) == h


def test_white_lab():
    L, a, b = rgb_to_lab(np.array([255, 255, 255]))
    assert L == pytest.approx(100, abs=0.01) and abs(a) < 0.01 and abs(b) < 0.01


def test_ita():
    assert ita_degrees(70, 15) == pytest.approx(53.13, abs=0.01)
    assert ita_category(60) == "very_light"
    assert ita_category(-40) == "deep"


def test_shades_of_gray_removes_cast():
    rng = np.random.default_rng(1)
    scene = rng.integers(40, 220, size=(120, 120, 3)).astype(np.float64)
    cast = scene * np.array([1.0, 0.92, 0.70])   # warm (tungsten-like) cast
    res = shades_of_gray(cast.clip(0, 255).astype(np.uint8))
    assert res.cast_strength > 0.05
    m = res.image.reshape(-1, 3).mean(axis=0)
    assert abs(m[0] - m[2]) < 0.35 * abs(cast.reshape(-1, 3).mean(axis=0)[0] - cast.reshape(-1, 3).mean(axis=0)[2])
