#!/usr/bin/env bash
# Fetch MediaPipe model files used by the body-analysis pipeline (Apache-2.0).
set -euo pipefail
DIR="$(cd "$(dirname "$0")/.." && pwd)/models"
mkdir -p "$DIR"
BASE=https://storage.googleapis.com/mediapipe-models
curl -fL "$BASE/pose_landmarker/pose_landmarker_full/float16/latest/pose_landmarker_full.task" -o "$DIR/pose_landmarker_full.task"
echo "Saved to $DIR"; ls -lh "$DIR"
