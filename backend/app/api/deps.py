from __future__ import annotations

from fastapi import Depends, HTTPException, status
from fastapi.security import OAuth2PasswordBearer
from sqlalchemy.orm import Session

from ai.llm.claude import ClaudeClient
from ai.vision.garment_vision import ClaudePerception, GarmentVisionEngine
from ai.vision.pose import PoseEstimator
from app.core.config import get_settings
from app.core.security import decode_token
from app.db.session import get_db
from app.models.entities import User

oauth2 = OAuth2PasswordBearer(tokenUrl="/api/v1/auth/login")


def current_user(token: str = Depends(oauth2), db: Session = Depends(get_db)) -> User:
    uid = decode_token(token)
    user = db.get(User, uid) if uid else None
    if user is None or not user.is_active:
        raise HTTPException(status.HTTP_401_UNAUTHORIZED, "Invalid or expired token",
                            headers={"WWW-Authenticate": "Bearer"})
    return user


_claude: ClaudeClient | None = None
_vision: GarmentVisionEngine | None = None
_pose: PoseEstimator | None = None


def claude_client() -> ClaudeClient:
    global _claude
    if _claude is None:
        s = get_settings()
        _claude = ClaudeClient(api_key=s.anthropic_api_key, reasoning_model=s.reasoning_model, vision_model=s.vision_model)
    return _claude


def vision_engine(db: Session = Depends(get_db)) -> GarmentVisionEngine:
    """Claude perception + empirical confidence calibration + optional CLIP cross-check."""
    global _vision
    if _vision is None:
        from ai.vision.verification import ClipVerifier
        from app.services.learning import load_attr_calibration

        verifier = ClipVerifier()
        _vision = GarmentVisionEngine(ClaudePerception(claude_client()),
                                      verifier=verifier if verifier.available else None,
                                      calibration=load_attr_calibration(db))
    return _vision


def pose_estimator() -> PoseEstimator:
    global _pose
    if _pose is None:
        _pose = PoseEstimator()
    return _pose
