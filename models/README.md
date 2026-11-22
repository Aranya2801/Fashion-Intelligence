# models/

Model weights are **not** committed. `scripts/download_models.sh` fetches:

| File | Model | Licence | Used by |
|---|---|---|---|
| `pose_landmarker_full.task` | MediaPipe Pose Landmarker (BlazePose GHUM 3D, full) | Apache-2.0 | `ai/vision/pose.py` |

Optional: OpenCLIP ViT-B/32 (`pip install open_clip_torch torch`, weights downloaded on first use) for `ai/embeddings/encoders.py::ClipEncoder`.

Face detection uses OpenCV's bundled Haar cascades (no download). Garment semantics and the stylist use the Claude API (`ANTHROPIC_API_KEY`).
