"""End-to-end API flow on SQLite (PostgreSQL-specific paths are covered in CI with docker-compose)."""
import io
import json
import os

import cv2
import numpy as np
import pytest
from PIL import Image

os.environ["DATABASE_URL"] = os.getenv("TEST_DATABASE_URL", "sqlite:///./test_aranya.db")
os.environ["ANTHROPIC_API_KEY"] = ""
os.environ["JWT_SECRET"] = "test-secret-test-secret-test-secret-123"


@pytest.fixture(scope="module")
def client(tmp_path_factory):
    os.environ["ARANYA_STORAGE_DIR"] = str(tmp_path_factory.mktemp("store"))
    from app.core.config import get_settings
    get_settings.cache_clear()
    from app.db.session import Base, engine, reset_engine
    reset_engine()
    import app.models.entities  # noqa: F401
    Base.metadata.drop_all(engine())
    Base.metadata.create_all(engine())
    from app.main import app
    from fastapi.testclient import TestClient
    with TestClient(app) as c:
        yield c
    Base.metadata.drop_all(engine())
    try:
        os.remove("test_aranya.db")
    except FileNotFoundError:
        pass


def _png(hex_color: str) -> bytes:
    rgb = tuple(int(hex_color[i:i + 2], 16) for i in (1, 3, 5))
    img = np.full((360, 360, 3), 246 if sum(rgb) < 520 else 70, np.uint8)  # light garments shot on a dark backdrop
    cv2.rectangle(img, (90, 60), (270, 320), rgb, -1)
    buf = io.BytesIO()
    Image.fromarray(img).save(buf, "PNG")
    return buf.getvalue()


@pytest.fixture(scope="module")
def auth(client):
    r = client.post("/api/v1/auth/register", json={"email": "aranya@example.com", "password": "correct horse battery",
                                                   "display_name": "Aranya Ghosh", "age": 24, "gender": "male"})
    assert r.status_code == 201
    return {"Authorization": f"Bearer {r.json()['access_token']}"}


def test_auth(client, auth):
    assert client.get("/api/v1/auth/me", headers=auth).json()["display_name"] == "Aranya Ghosh"
    assert client.get("/api/v1/auth/me").status_code == 401
    r = client.post("/api/v1/auth/login", data={"username": "aranya@example.com", "password": "correct horse battery"})
    assert r.status_code == 200


def test_full_flow(client, auth):
    h = auth
    assert client.put("/api/v1/dna/style", headers=h, json={
        "aesthetics": ["modern_minimal", "quiet_luxury"], "fits": ["regular", "slim"], "avoid_fits": ["oversized"],
    }).status_code == 200
    assert client.put("/api/v1/dna/context", headers=h, json={"city": "Kolkata", "occasions": ["college", "dinner"]}).status_code == 200
    # manual body + colour corrections (no photos needed)
    client.patch("/api/v1/dna/physical", headers=h, json={"field": "torso_length", "value": "long"})
    client.patch("/api/v1/dna/physical", headers=h, json={"field": "frame", "value": "balanced"})

    items = [("leather_jacket", "#111111"), ("t_shirt", "#f7f8fa"), ("crewneck_sweater", "#ece3cf"),
             ("jeans", "#2d3c55"), ("tailored_trousers", "#36393d"), ("white_sneakers", "#f7f8fa"),
             ("chelsea_boots", "#111111"), ("t_shirt", "#e0682b")]
    ids = []
    for sub, col in items:
        r = client.post("/api/v1/garments/analyze", headers=h, files={"image": ("g.png", _png(col), "image/png")},
                        data={"hints": json.dumps({"subcategory": sub})})
        assert r.status_code == 200, r.text
        d = r.json()
        assert d["garment"]["subcategory"] == sub
        r2 = client.post("/api/v1/wardrobe", headers=h, json={"garment": d["garment"], "draft_id": d["draft_id"]})
        assert r2.status_code == 201
        ids.append(r2.json()["id"])

    # unknown garment without perception → asks the user instead of guessing
    r = client.post("/api/v1/garments/analyze", headers=h, files={"image": ("g.png", _png("#5d6236"), "image/png")})
    assert r.json()["status"] == "needs_user_input"

    w = client.get("/api/v1/wardrobe", headers=h).json()
    assert w["count"] == len(items)

    r = client.post("/api/v1/recommendations/style", headers=h, json={"anchor_item_id": ids[0], "use_weather": False})
    assert r.status_code == 200, r.text
    looks = r.json()["looks"]
    assert len(looks) >= 3
    for lk in looks:
        assert ids[0] in [i["id"] for i in lk["items"]]
        assert set(lk["breakdown"]) >= {"body", "color", "style", "occasion", "weather", "preference"}
        assert lk["why_it_works"]

    r = client.post("/api/v1/recommendations/style", headers=h, json={"anchor_item_id": ids[0], "wardrobe_only": True,
                                                                     "use_weather": False})
    assert all(i["owned"] for lk in r.json()["looks"] for i in lk["items"])

    r = client.post("/api/v1/recommendations/why-not", headers=h, json={"item_ids": [ids[0], ids[7], ids[3], ids[5]],
                                                                       "aesthetic": "modern_minimal"})
    wn = r.json()
    assert wn["main_issues"] and wn["alternative"]["overall"] > wn["original"]["overall"]

    oid = looks[0]["id"]
    fb = client.post("/api/v1/feedback", headers=h, json={"outfit_id": oid, "kind": "love"}).json()
    assert fb["predicted_after"] > fb["predicted_before"]
    phys_before = client.get("/api/v1/dna", headers=h).json()["dna"]["physical"]
    client.post("/api/v1/feedback", headers=h, json={"outfit_id": looks[1]["id"], "kind": "dislike"})
    assert client.get("/api/v1/dna", headers=h).json()["dna"]["physical"] == phys_before

    m = client.post(f"/api/v1/outfits/{oid}/modify", headers=h, json={"directive": "date"})
    assert m.status_code == 200
    assert client.patch(f"/api/v1/outfits/{oid}", headers=h, json={"saved": True, "rating": 5}).json()["saved"]
    assert len(client.get("/api/v1/outfits", headers=h).json()["outfits"]) == 1

    c = client.post("/api/v1/stylist/chat", headers=h, json={"message": "I don't want anything oversized. Make it more minimal",
                                                            "anchor_item_id": ids[0]}).json()
    assert c["mode"] == "offline" and c["outfits"]

    g = client.get("/api/v1/wardrobe/gaps?threshold=70", headers=h).json()
    assert "recommendations" in g

    sim = client.get(f"/api/v1/wardrobe/{ids[1]}/similar", headers=h).json()["similar"]
    assert sim[0]["id"] == ids[7]  # the other T-shirt is the nearest neighbour

    assert client.post("/api/v1/tryon", headers=h).status_code == 501
    s = client.get("/api/v1/dna/summary", headers=h).json()
    assert s["style"]["completeness"] > 0


def test_ownership_isolation(client, auth):
    r = client.post("/api/v1/auth/register", json={"email": "other@example.com", "password": "another long password",
                                                   "display_name": "Other"})
    h2 = {"Authorization": f"Bearer {r.json()['access_token']}"}
    mine = client.get("/api/v1/wardrobe", headers=auth).json()["categories"]
    some_id = next(x["id"] for v in mine.values() for x in v)
    assert client.patch(f"/api/v1/wardrobe/{some_id}", headers=h2, json={"name": "x"}).status_code == 404


def test_v02_learning_sessions_memory(client, auth):
    h = auth
    ids = [x["id"] for v in client.get("/api/v1/wardrobe", headers=h).json()["categories"].values() for x in v]
    rec = client.post("/api/v1/recommendations/style", headers=h, json={"anchor_item_id": ids[0], "use_weather": False}).json()
    looks = rec["looks"]
    client.post("/api/v1/feedback", headers=h, json={"outfit_id": looks[0]["id"], "kind": "love"})
    r2 = client.post("/api/v1/feedback", headers=h, json={"outfit_id": looks[-1]["id"], "kind": "dislike"}).json()
    assert r2["ranking"]["ltr_pairs"] >= 1
    st = client.get("/api/v1/learning/state", headers=h).json()
    assert st["ltr"]["pairs"] >= 1 and set(st["ltr"]["relative_importance"]) >= {"body", "color"}

    c1 = client.post("/api/v1/stylist/chat", headers=h, json={"message": "I have a dinner tonight. Make it more minimal."}).json()
    sid = c1["session_id"]
    assert c1["faithfulness"]["passed"] and c1["plan"]["intent"] == "generate"
    assert any("[event]" in m for m in c1["memories_saved"])
    c2 = client.post("/api/v1/stylist/chat", headers=h, json={"message": "what about shoes for the dinner?", "session_id": sid}).json()
    assert any("dinner" in m for m in c2["memories_used"])
    sess = client.get(f"/api/v1/stylist/sessions/{sid}", headers=h).json()
    assert len(sess["messages"]) == 4 and sess["messages"][1]["outfits"]
    mems = client.get("/api/v1/stylist/memories", headers=h).json()["memories"]
    assert client.delete(f"/api/v1/stylist/memories/{mems[0]['id']}", headers=h).status_code == 204
    assert client.post("/api/v1/learning/attribute-calibration/refit", headers=h).status_code == 200
