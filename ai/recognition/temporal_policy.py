"""Decision policy for isolated dynamic clips (P5.3). Pure functions; no model or file I/O.

Order: insufficient landmarks -> capture quality -> no movement -> out of distribution -> low score
-> recognized. Scores are GRU softmax values: the validation split has no errors to calibrate against,
so they are reported as uncalibrated scores, never as probabilities of being correct.
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

SCORE_NOTE = ("Uncalibrated model score (softmax). Validation had no errors to calibrate against; "
              "it is not a probability of being correct and not a skill score.")
MESSAGE_KEYS = {
    "recognized": "dynamic.recognized", "unknown": "dynamic.unknown", "no_sign": "dynamic.no_sign",
    "low_quality": "dynamic.low_quality", "insufficient_landmarks": "dynamic.insufficient_landmarks",
    "model_unavailable": "dynamic.model_unavailable",
}
ENCODER_REASONS = {"SHORT": "TOO_FEW_FRAMES", "LOW_POSE": "LOW_POSE",
                   "NO_USABLE_HAND": "NO_HANDS", "NO_RETAINED_HAND": "NO_HANDS"}


@dataclass
class Calibration:
    calibration_id: str
    checkpoint_sha256: str
    score_threshold: float
    ood_threshold: float
    min_hand_fraction: float
    min_wrist_range: float
    min_shape_std: float
    max_gap_ms: float
    ood_means: np.ndarray = field(repr=False, default=None)
    ood_precision: np.ndarray = field(repr=False, default=None)
    summary: dict = field(default_factory=dict)

    @classmethod
    def load(cls, path: Path, data: dict, ood_bytes_sha: str, embedding_dim: int, n_classes: int) -> "Calibration":
        t = data["thresholds"]
        values = [float(t[k]) for k in ("score_threshold", "ood_threshold", "min_hand_fraction",
                                        "min_wrist_range", "min_shape_std", "max_gap_ms")]
        if not all(np.isfinite(values)) or not 0 < values[0] < 1 or values[1] <= 0:
            raise ValueError("invalid thresholds")
        if ood_bytes_sha != data["ood_stats_sha256"]:
            raise ValueError("OOD statistics do not match the recorded SHA-256")
        with np.load(Path(path).parent / data["ood_stats"]) as z:
            means, prec = np.asarray(z["means"], np.float64), np.asarray(z["precision"], np.float64)
        if means.shape != (n_classes, embedding_dim) or prec.shape != (embedding_dim, embedding_dim):
            raise ValueError("OOD statistics shape mismatch")
        if not (np.isfinite(means).all() and np.isfinite(prec).all() and np.allclose(prec, prec.T, atol=1e-6)
                and np.linalg.eigvalsh(prec).min() > 0):
            raise ValueError("OOD precision must be finite symmetric positive definite")
        return cls(data["calibration_id"], data["checkpoint_sha256"], *values, means, prec,
                   data.get("validation_summary", {}))

    def public(self) -> dict:
        return {"calibration_id": self.calibration_id, "score_threshold": self.score_threshold,
                "ood_threshold": self.ood_threshold, "min_hand_fraction": self.min_hand_fraction,
                "min_wrist_range": self.min_wrist_range, "min_shape_std": self.min_shape_std,
                "max_gap_ms": self.max_gap_ms, "score_note": SCORE_NOTE, "summary": self.summary}


def sequence_stats(seq, timestamps_ms=None) -> dict:
    """Rate-robust summaries of retained rows (body units). Same definitions as calibration."""
    x, ok = seq.x, seq.observed
    wrist, shape = 0.0, 0.0
    for s in range(2):
        m = ok[:, 1 + s]
        if m.sum() < 2:
            continue
        w = x[m, 21 + 63 * s:23 + 63 * s]
        wrist = max(wrist, float(np.linalg.norm(w.max(0) - w.min(0))))
        shape = max(shape, float(x[m, 24 + 63 * s:84 + 63 * s].std(0).mean()))
    out = {"rows_received": int(seq.source_length), "rows_used": int(len(x)),
           "hand_fraction": round(float(ok[:, 1:].any(1).mean()), 4), "pose_fraction": round(float(ok[:, 0].mean()), 4),
           "wrist_range": round(wrist, 4), "shape_std": round(shape, 4),
           "duration_ms": None, "observed_rows_per_s": None, "max_gap_ms": None}
    if timestamps_ms is not None and len(timestamps_ms) > 1:
        t = np.asarray(timestamps_ms, np.float64)
        gaps = np.diff(t)
        dur = float(t[-1] - t[0])
        out.update(duration_ms=round(dur, 1), max_gap_ms=round(float(gaps.max()), 1),
                   observed_rows_per_s=round((len(t) - 1) / dur * 1000, 2) if dur > 0 else None)
    return out


def softmax(logits: np.ndarray) -> np.ndarray:
    z = np.asarray(logits, np.float64) - np.max(logits)
    e = np.exp(z)
    return e / e.sum()


def mahalanobis_min(emb: np.ndarray, cal: Calibration) -> float:
    d = cal.ood_means - np.asarray(emb, np.float64)[None]
    return float(np.einsum("kd,de,ke->k", d, cal.ood_precision, d).min())


def _result(status, reasons, prediction=None, candidates=(), scores=None) -> dict:
    return {"status": status, "reason_codes": list(reasons), "message_key": MESSAGE_KEYS[status],
            "prediction": prediction, "candidates": list(candidates), "scores": scores or {},
            "score_note": SCORE_NOTE}


def unavailable(errors) -> dict:
    r = _result("model_unavailable", ["STARTUP_VALIDATION_FAILED"])
    r["errors"] = list(errors)
    return r


def gate(encoder_reasons, stats: dict, cal: Calibration) -> tuple[str, list[str]] | None:
    """Model-free checks. Returns (status, reasons) when the clip must not be scored."""
    if encoder_reasons:
        return "insufficient_landmarks", sorted({ENCODER_REASONS.get(r, r) for r in encoder_reasons})
    if stats["hand_fraction"] < cal.min_hand_fraction:
        return "insufficient_landmarks", ["HANDS_RARELY_VISIBLE"]
    if stats["max_gap_ms"] is not None and stats["max_gap_ms"] > cal.max_gap_ms:
        return "low_quality", ["CAPTURE_GAPS"]
    if stats["wrist_range"] < cal.min_wrist_range and stats["shape_std"] < cal.min_shape_std:
        return "no_sign", ["NO_MOVEMENT"]
    return None


def decide(encoder_reasons, stats, logits, embedding, cal: Calibration, top_k: int = 3) -> dict:
    g = gate(encoder_reasons, stats, cal)
    if g:
        return _result(*g)
    p = softmax(logits)
    order = np.argsort(-p)
    top = float(p[order[0]])
    margin = float(top - p[order[1]])
    dist = mahalanobis_min(embedding, cal)
    cands = [{"class_index": int(i), "score": round(float(p[i]), 4), "rank": r + 1} for r, i in enumerate(order[:top_k])]
    scores = {"top1_score": round(top, 4), "margin": round(margin, 4), "ood_distance": round(dist, 3)}
    if dist > cal.ood_threshold:
        return _result("unknown", ["OUT_OF_DISTRIBUTION"], None, cands, scores)
    if top < cal.score_threshold:
        return _result("unknown", ["LOW_CONFIDENCE"], None, cands, scores)
    pred = {"class_index": int(order[0]), "score": round(top, 4)}
    return _result("recognized", [], pred, cands, scores)


def load_json(path: Path) -> tuple[dict, bytes]:
    raw = Path(path).read_bytes()
    return json.loads(raw), raw
