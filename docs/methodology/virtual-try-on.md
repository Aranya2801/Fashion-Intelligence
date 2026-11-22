# Virtual try-on — integration contract (experimental / future work)

ARANYA does **not** generate try-on images today and never presents a flat-lay or composite as a try-on. `ai/tryon/interface.py` defines the contract:

```python
class TryOnModel(Protocol):
    model_id: str
    available: bool
    def render(self, request: TryOnRequest) -> TryOnResult: ...
```

`TryOnResult` must carry quality checks so the UI can refuse bad renders:

* `identity_similarity` — cosine similarity of face embeddings (person vs render); reject below a threshold.
* `garment_color_delta_e` — mean CIEDE2000 between the garment's measured colour and the rendered garment region (ARANYA already has both measurement tools).
* `warnings` — artefacts, occlusions, pose mismatch.

**Candidate models** (diffusion-based image VTON; check licences, most are research/non-commercial): IDM-VTON, OOTDiffusion, StableVITON, CatVTON. They need a GPU worker; the recommended deployment is a separate queue-backed service (`/tryon` enqueues, a worker renders, results stored as private images).

**Pipeline**: person photo → pose + human parsing → agnostic person image → per-garment warping/conditioning (multi-garment outfits rendered sequentially: bottom, top, outer) → post-checks above → private storage.

Until a model is configured, `POST /api/v1/tryon` returns **501** with this explanation.
