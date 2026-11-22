"""
Pose estimation adapter (MediaPipe Pose Landmarker, BlazePose GHUM 3D).

The model file is not bundled. Run `scripts/download_models.sh` to fetch
`pose_landmarker_full.task` into `models/`. If the file is missing,
`PoseUnavailable` is raised — the system never fabricates landmarks; the
onboarding flow then falls back to manual measurements.
"""
from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

import numpy as np

DEFAULT_MODEL = Path(os.getenv("ARANYA_MODELS_DIR", Path(__file__).resolve().parents[2] / "models")) / "pose_landmarker_full.task"

# BlazePose 33-landmark topology (subset used here)
NOSE, L_EAR, R_EAR = 0, 7, 8
L_SHOULDER, R_SHOULDER = 11, 12
L_ELBOW, R_ELBOW = 13, 14
L_WRIST, R_WRIST = 15, 16
L_HIP, R_HIP = 23, 24
L_KNEE, R_KNEE = 25, 26
L_ANKLE, R_ANKLE = 27, 28
L_HEEL, R_HEEL = 29, 30


class PoseUnavailable(RuntimeError):
    pass


@dataclass
class PoseResult:
    landmarks: np.ndarray          # (33, 4) → x_px, y_px, z (relative), visibility
    mask: np.ndarray | None        # HxW float32 person probability
    width: int
    height: int

    def pt(self, idx: int) -> np.ndarray:
        return self.landmarks[idx, :2]

    def vis(self, *idx: int) -> float:
        return float(np.mean([self.landmarks[i, 3] for i in idx]))


class PoseEstimator:
    def __init__(self, model_path: str | Path = DEFAULT_MODEL):
        self.model_path = Path(model_path)
        self._landmarker = None

    @property
    def available(self) -> bool:
        return self.model_path.exists()

    def _load(self):
        if self._landmarker is not None:
            return self._landmarker
        if not self.available:
            raise PoseUnavailable(
                f"Pose model not found at {self.model_path}. Run scripts/download_models.sh "
                "or enter measurements manually."
            )
        from mediapipe.tasks import python as mp_tasks
        from mediapipe.tasks.python import vision

        opts = vision.PoseLandmarkerOptions(
            base_options=mp_tasks.BaseOptions(model_asset_path=str(self.model_path)),
            running_mode=vision.RunningMode.IMAGE,
            output_segmentation_masks=True,
            num_poses=1,
        )
        self._landmarker = vision.PoseLandmarker.create_from_options(opts)
        return self._landmarker

    def detect(self, rgb: np.ndarray) -> PoseResult:
        import mediapipe as mp

        lm = self._load()
        h, w = rgb.shape[:2]
        res = lm.detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=np.ascontiguousarray(rgb)))
        if not res.pose_landmarks:
            raise PoseUnavailable("No person detected in the photograph.")
        pts = np.array(
            [[p.x * w, p.y * h, p.z, getattr(p, "visibility", 1.0) or 0.0] for p in res.pose_landmarks[0]],
            dtype=np.float64,
        )
        mask = None
        if res.segmentation_masks:
            mask = np.asarray(res.segmentation_masks[0].numpy_view(), dtype=np.float32)
            if mask.ndim == 3:
                mask = mask[..., 0]
        return PoseResult(landmarks=pts, mask=mask, width=w, height=h)
