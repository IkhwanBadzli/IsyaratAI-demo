"""Quality checks and the recognition decision policy (P3).

Statuses (handbook §9 plus the explicit insufficient-landmarks state requested for P3):
  recognized             calibrated top-1 probability >= threshold, inputs pass all checks
  unknown                landmarks fine, but low confidence or outside the training distribution
  no_sign                hands detected but resting (below the signing space seen in validation)
  low_quality            landmarks present but unreliable (shoulders outside the frame - never seen in train/val -,
                         dark, hand out of frame, hand/pose mismatch)
  insufficient_landmarks no person pose, or NO HAND detected: never predicted, even though some classes
                         could be guessed from body pose alone (P2.1 found this shortcut)
  model_unavailable      startup validation failed

`confidence` is a temperature-scaled softmax probability fitted on VALIDATION data of a signer-unverified
split. It is not a probability of being correct for a new signer and not a learner skill score.
"""

from __future__ import annotations

import hashlib
import io
import json
import math
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

MESSAGE_KEYS = {
    "recognized": "recognition.recognized",
    "unknown": "recognition.unknown_sign",
    "no_sign": "recognition.no_sign",
    "low_quality": "recognition.improve_conditions",
    "insufficient_landmarks": "recognition.show_hands_and_upper_body",
    "model_unavailable": "recognition.model_unavailable",
}
CONFIDENCE_NOTE = ("Calibrated on validation data (signer-unverified MyWSL2023 split). Not a guarantee of "
                   "correctness and not a measure of signing skill.")


@dataclass
class Calibration:
    calibration_id: str
    checkpoint_sha256: str
    fitted_on: str
    temperature: float
    conf_threshold: float
    ood_threshold: float | None
    min_luma: float
    max_hand_outside_share: float
    max_assign_dist: float
    rest_wrist_y: float | None
    require_shoulders_in_frame: bool = True
    ood_means: np.ndarray | None = None
    ood_precision: np.ndarray | None = None
    raw: dict | None = None

    @classmethod
    def load(cls, path: Path, *, n_classes: int = 10, embedding_dim: int = 256,
             data: dict | None = None) -> "Calibration":
        d = data if data is not None else json.loads(path.read_text(encoding="utf-8"))
        # Reject NaN/Infinity even in the public validation summary.
        json.dumps(d, allow_nan=False)
        t = d["thresholds"]

        def number(source, key, low, high=math.inf, *, exclusive=False):
            v = source[key]
            if (type(v) not in (float, int) or not math.isfinite(v)
                    or v < low or (exclusive and v == low) or v > high):
                raise ValueError(f"Invalid calibration value: {key}")
            return v

        if not isinstance(d["calibration_id"], str) or not d["calibration_id"].strip():
            raise ValueError("Invalid calibration ID")
        if d["split"] != "mywsl2023-v1raw-grouped-r1/val.csv" or d["fitted_on"] != "val":
            raise ValueError("Unexpected calibration split")
        if t["require_shoulders_in_frame"] is not True:
            raise ValueError("The shoulder check is required")
        c = cls(calibration_id=d["calibration_id"], checkpoint_sha256=d["checkpoint_sha256"],
                fitted_on=d["fitted_on"], raw=d,
                temperature=number(d, "temperature", 0, exclusive=True),
                conf_threshold=number(t, "conf_threshold", 0, 1, exclusive=True),
                ood_threshold=number(t, "ood_threshold", 0, exclusive=True),
                min_luma=number(t, "min_luma", 0, 255),
                max_hand_outside_share=number(t, "max_hand_outside_share", 0, 1),
                max_assign_dist=number(t, "max_assign_dist", 0, exclusive=True),
                rest_wrist_y=number(t, "rest_wrist_y", 0, exclusive=True))
        name = d["ood_stats"]
        if not name or Path(name).name != name or not name.endswith(".npz"):
            raise ValueError("Expected a local OOD archive")
        payload = (path.parent / name).read_bytes()
        if hashlib.sha256(payload).hexdigest() != d["ood_stats_sha256"]:
            raise ValueError("OOD checksum mismatch")
        with np.load(io.BytesIO(payload), allow_pickle=False) as archive:
            if sorted(archive.files) != ["means", "precision"]:
                raise ValueError("Unexpected OOD archive members")
            means, precision = archive["means"], archive["precision"]
        for array, shape in ((means, (n_classes, embedding_dim)), (precision, (embedding_dim, embedding_dim))):
            if array.shape != shape or array.dtype.kind != "f" or not np.isfinite(array).all():
                raise ValueError("Invalid OOD aggregate")
        if not np.allclose(precision, precision.T, atol=1e-7):
            raise ValueError("Asymmetric OOD precision")
        np.linalg.cholesky(precision)  # shared inverse covariance must be positive definite
        c.ood_means, c.ood_precision = means, precision
        return c

    def public(self) -> dict:
        return {"calibration_id": self.calibration_id, "fitted_on": self.fitted_on, "temperature": self.temperature,
                "thresholds": self.raw["thresholds"], "validation_summary": self.raw.get("validation_summary"),
                "note": CONFIDENCE_NOTE}


# ---------------------------------------------------------------------------------------- metrics
def image_luma(rgb: np.ndarray) -> float:
    h, w = rgb.shape[:2]
    small = cv2.resize(rgb, (160, max(1, int(160 * h / w))), interpolation=cv2.INTER_AREA)
    return float(cv2.cvtColor(small, cv2.COLOR_RGB2GRAY).mean())


def quality_metrics(rgb: np.ndarray, det: dict) -> dict:
    h, w = rgb.shape[:2]
    return landmark_quality(det, (h, w), image_luma(rgb))


def landmark_quality(det: dict, frame_hw: tuple[int, int], luma: float) -> dict:
    """Quality measurements from landmarks plus a mean luma (server-computed, or browser-computed in P5.4)."""
    h, w = frame_hw
    outside = []
    for hl in det["hands"]:
        p = np.asarray(hl)[:, :2]
        outside.append(float(np.mean((p[:, 0] < 0) | (p[:, 0] >= w) | (p[:, 1] < 0) | (p[:, 1] >= h))))
    sh_in = None
    if det.get("pose") is not None:
        s = det["pose"][[11, 12], :2]
        sh_in = bool(((s[:, 0] >= 0) & (s[:, 0] < w) & (s[:, 1] >= 0) & (s[:, 1] < h)).all())
    return {"image_wh": [w, h], "luma_mean": round(luma, 1), "shoulders_in_frame": sh_in,
            "hand_outside_share_max": round(max(outside), 3) if outside else None}


def pose_metrics(pose: np.ndarray, hands: dict, finfo: dict) -> dict:
    from training.preprocess_roi import body_scale
    sc = body_scale(pose)
    origin = (pose[11, :2] + pose[12, :2]) / 2
    wy = [float((np.asarray(hands["img"][k])[0, 1] - origin[1]) / sc) for k in finfo["slots"].values()]
    return {"body_scale_px": round(float(sc), 1),
            "hand_wrist_y_min": round(min(wy), 3) if wy else None}   # body units below the shoulder line


def softmax_t(logits: np.ndarray, temperature: float) -> np.ndarray:
    z = logits / temperature
    z = z - z.max(axis=-1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=-1, keepdims=True)


def mahalanobis_min(emb: np.ndarray, means: np.ndarray, precision: np.ndarray) -> float:
    d = emb[None, :] - means
    return float(np.min(np.einsum("ij,jk,ik->i", d, precision, d)))


# ---------------------------------------------------------------------------------------- decision
def _result(status: str, reasons: list[str], prediction=None, candidates=None, confidence_scores=None) -> dict:
    return {"status": status, "reason_codes": reasons, "message_key": MESSAGE_KEYS[status],
            "prediction": prediction, "candidates": candidates or [], "scores": confidence_scores or {},
            "confidence_note": CONFIDENCE_NOTE}


def unavailable(errors: list[str]) -> dict:
    r = _result("model_unavailable", ["STARTUP_VALIDATION_FAILED"])
    r["errors"] = errors
    return r


def decide(a, cal: Calibration, top_k: int = 3) -> dict:
    """a: landmark_service.Analysis. Returns the status dict (labels filled in by the service)."""
    if type(top_k) is not int or not 1 <= top_k <= 5:
        raise ValueError("top_k must be an integer from 1 to 5")
    if not a.pose_detected:
        return _result("insufficient_landmarks", ["NO_POSE"])
    if a.n_hands == 0:
        return _result("insufficient_landmarks", ["NO_HANDS"])
    q = a.quality
    reasons = []
    if cal.require_shoulders_in_frame and q.get("shoulders_in_frame") is False:
        reasons.append("UPPER_BODY_NOT_VISIBLE")
    if q["luma_mean"] < cal.min_luma:
        reasons.append("LOW_LIGHT")
    if q["hand_outside_share_max"] is not None and q["hand_outside_share_max"] > cal.max_hand_outside_share:
        reasons.append("HAND_OUT_OF_FRAME")
    dists = list(q.get("hand_assign_dist", {}).values())
    # Match the validation calibration rule. One reliable wrist suffices.
    if dists and min(dists) > cal.max_assign_dist:
        reasons.append("HAND_POSE_MISMATCH")
    if reasons:
        return _result("low_quality", reasons)
    if cal.rest_wrist_y is not None and q.get("hand_wrist_y_min") is not None and q["hand_wrist_y_min"] > cal.rest_wrist_y:
        return _result("no_sign", ["HANDS_AT_REST"])
    p = softmax_t(a.logits, cal.temperature)
    order = np.argsort(-p)
    margin = float(p[order[0]] - p[order[1]])
    cands = [{"class_index": int(i), "probability": round(float(p[i]), 4), "rank": r + 1} for r, i in enumerate(order[:top_k])]
    scores = {"top1_probability": round(float(p[order[0]]), 4),
              "margin_top1_top2": round(margin, 4)}
    if cal.ood_threshold is not None and cal.ood_means is not None:
        d = mahalanobis_min(a.embedding, cal.ood_means, cal.ood_precision)
        scores["ood_distance"] = round(d, 2)
        if d > cal.ood_threshold:
            return _result("unknown", ["OUT_OF_DISTRIBUTION"], None, cands, scores)
    if p[order[0]] < cal.conf_threshold:
        return _result("unknown", ["LOW_CONFIDENCE"], None, cands, scores)
    pred = {"class_index": int(order[0]), "confidence": round(float(p[order[0]]), 4)}
    return _result("recognized", [], pred, cands, scores)
