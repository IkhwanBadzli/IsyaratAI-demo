"""P5.4 browser-side landmark input: strict validation of one MediaPipe detection sent as JSON.

The browser runs MediaPipe Tasks for Web (same 1.5.0 release and the same .task files as the Python
pipeline) and sends what `training.extract_landmarks.detect_full` would return. Features, hand slot
assignment, rejection policy and the classifiers stay in Python, so training/inference parity is the
same code. Image pixels never reach the server in this mode, which is why the static gate's mean luma
is computed in the browser (documented as an approximation of the server's INTER_AREA value).

Coordinates are in pixels of the unmirrored frame the browser analysed (x, y, z*width, visibility),
world landmarks in metres, as in detect_full.
"""
from __future__ import annotations

import math

import numpy as np

from ai.recognition.landmark_service import InputError

SOURCES = ("mediapipe-tasks-web-1.5.0",)        # browser runtime must match the Python 1.5.0 models
KEYS = {"frame_hw", "pose", "pose_world", "pose_stage", "hands", "hands_world", "handedness"}


def _matrix(v, rows: int, cols: int, name: str, bound: float) -> np.ndarray:
    try:
        a = np.asarray(v, dtype=np.float64)
    except (TypeError, ValueError):
        raise InputError("INVALID_DETECTION", f"{name} must be numeric") from None
    if a.shape != (rows, cols):
        raise InputError("INVALID_DETECTION", f"{name} must be {rows}x{cols}")
    if not np.isfinite(a).all() or np.abs(a).max(initial=0) > bound:
        raise InputError("INVALID_DETECTION", f"{name} has non-finite or out-of-range values")
    return a.astype(np.float32)


def parse_detection(obj, limits: dict, world: bool = True) -> dict:
    """Validate one detection. `world=False` (dynamic rows) accepts and ignores missing world landmarks."""
    if not isinstance(obj, dict) or not {"frame_hw", "pose", "hands"} <= set(obj) or set(obj) - KEYS:
        raise InputError("INVALID_DETECTION", "unexpected detection fields")
    hw = obj["frame_hw"]
    if (not isinstance(hw, list) or len(hw) != 2 or not all(isinstance(x, int) and not isinstance(x, bool) for x in hw)):
        raise InputError("INVALID_DETECTION", "frame_hw must be two integers")
    h, w = hw
    if min(h, w) < limits["min_side_px"] or max(h, w) > limits["max_side_px"] or h * w > limits["max_pixels"]:
        raise InputError("IMAGE_SIZE", "frame size outside the allowed range")
    span = 10.0 * max(h, w)                                  # pixel coordinates may fall outside the frame
    hands_in = obj["hands"]
    if not isinstance(hands_in, list) or len(hands_in) > 2:
        raise InputError("INVALID_DETECTION", "at most two hands")
    hands = [_matrix(x, 21, 3, "hand", span) for x in hands_in]
    pose = None if obj["pose"] is None else _matrix(obj["pose"], 33, 4, "pose", span)
    if pose is not None and (pose[:, 3].min() < -0.01 or pose[:, 3].max() > 1.01):
        raise InputError("INVALID_DETECTION", "pose visibility must be in [0, 1]")
    stage = obj.get("pose_stage", -1 if pose is None else 0)
    if not isinstance(stage, int) or isinstance(stage, bool) or stage not in range(-1, 4) or (stage == -1) != (pose is None):
        raise InputError("INVALID_DETECTION", "pose_stage inconsistent with pose")
    det = {"pose": pose, "pose_world": None, "pose_stage": stage, "hands": hands, "hands_world": [],
           "handedness": [], "frame_hw": (h, w)}
    if world:
        hw_in, hd = obj.get("hands_world"), obj.get("handedness")
        if not isinstance(hw_in, list) or not isinstance(hd, list) or len(hw_in) != len(hands) or len(hd) != len(hands):
            raise InputError("INVALID_DETECTION", "hands_world and handedness must match hands")
        det["hands_world"] = [_matrix(x, 21, 3, "hand_world", 2.0) for x in hw_in]
        for item in hd:
            if (not isinstance(item, list) or len(item) != 2 or item[0] not in ("Left", "Right")
                    or not isinstance(item[1], (int, float)) or isinstance(item[1], bool)
                    or not math.isfinite(item[1]) or not 0 <= item[1] <= 1):
                raise InputError("INVALID_DETECTION", "handedness must be [Left|Right, score]")
            det["handedness"].append((item[0], float(item[1])))
        if pose is not None:
            if obj.get("pose_world") is None:
                raise InputError("INVALID_DETECTION", "pose_world required with pose")
            det["pose_world"] = _matrix(obj["pose_world"], 33, 3, "pose_world", 5.0)
    return det


def parse_luma(v) -> float:
    if not isinstance(v, (int, float)) or isinstance(v, bool) or not math.isfinite(v) or not 0 <= v <= 255:
        raise InputError("INVALID_DETECTION", "luma_mean must be a number in [0, 255]")
    return float(v)


def parse_source(v) -> str:
    if v not in SOURCES:
        raise InputError("UNSUPPORTED_LANDMARK_SOURCE", f"landmark source must be one of {list(SOURCES)}")
    return v
