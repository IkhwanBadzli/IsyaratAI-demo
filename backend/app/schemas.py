"""Pydantic response schemas for /api/v1 (documentation + validation of what the service returns)."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, ConfigDict

Status = Literal["recognized", "unknown", "no_sign", "low_quality", "insufficient_landmarks", "model_unavailable"]


class SignLabel(BaseModel):
    sign_id: str
    label_source: str
    gloss_ms: str
    label_ms: str
    label_en: str
    mapping_source: str
    linguistic_review_status: str


class Candidate(SignLabel):
    probability: float
    rank: int


class Prediction(SignLabel):
    confidence: float


class RecognitionResponse(BaseModel):
    model_config = ConfigDict(extra="allow", protected_namespaces=())
    status: Status
    reason_codes: list[str]
    message_key: str
    prediction: Prediction | None
    candidates: list[Candidate]
    scores: dict
    confidence_note: str
    tracking: dict | None = None
    quality: dict | None = None
    model: dict | None = None
    experimental_notice: str | None = None
    timing_ms: dict | None = None


class Health(BaseModel):
    model_config = ConfigDict(protected_namespaces=())
    status: Literal["ok", "degraded"]
    api_version: str
    inference_ready: bool
    model_id: str | None
    model_device: str | None
    landmark_device: str
    failed_checks: list[str]
    experimental: bool = True


class ErrorBody(BaseModel):
    code: str
    message: str


class ErrorResponse(BaseModel):
    error: ErrorBody
