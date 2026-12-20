"""P5.1 isolated sequences. Ordered rows are observations, not clock ticks."""
from dataclasses import dataclass

import numpy as np

from training.landmark_features import assign_hands

VERSION = "bim258-relative-153-v1"
BODY = (0, 11, 12, 13, 14, 15, 16)
WIDTH = 153
EPS = 1e-6


@dataclass(frozen=True)
class Sequence:
    x: np.ndarray                     # (observations,153)
    observed: np.ndarray              # usable pose, left, right before any imputation
    indices: np.ndarray               # source row indices
    timestamps: np.ndarray | None     # real capture times only
    source_length: int
    reasons: tuple[str, ...]


def from_detection(det: dict) -> np.ndarray:
    """Adapter for one unmirrored detect_full result. No tracking or FPS assumed."""
    height, width = det["frame_hw"]
    if height <= 0 or width <= 0:
        raise ValueError("Invalid frame dimensions")
    row = np.zeros(258, dtype=np.float32)
    pose = det["pose"]
    if pose is None:
        return row  # no anatomical assignment or scale without pose
    row[:132] = (pose / np.array([width, height, width, 1])).ravel()
    for slot, idx in assign_hands(pose, det["hands"]).items():
        hand = np.asarray(det["hands"][idx]) / np.array([width, height, width])
        row[132+63*slot:195+63*slot] = hand.ravel()
    return row


def encode(raw, timestamps=None, limit=128) -> Sequence:
    """No interpolation: the compact release does not supply frame times or gap locations."""
    a = np.asarray(raw, dtype=np.float32)
    if a.ndim != 2 or a.shape[1] != 258 or not len(a) or limit < 2:
        raise ValueError("Expected nonempty T x 258 and limit >=2")
    if not np.isfinite(a).all():
        raise ValueError("Non-finite landmarks")
    n = len(a)
    if timestamps is not None:
        timestamps = np.asarray(timestamps, dtype=np.float64)
        if timestamps.shape != (n,) or not np.isfinite(timestamps).all() or (np.diff(timestamps) <= 0).any():
            raise ValueError("Expected a strictly increasing capture timestamp for each row")
    pose = a[:, :132].reshape(n, 33, 4)
    p = pose[:, BODY]
    origin = (p[:, 1, :2] + p[:, 2, :2]) / 2
    scale = np.maximum(np.linalg.norm(p[:, 1, :2] - p[:, 2, :2], axis=1),
                       np.linalg.norm(p[:, 0, :2] - origin, axis=1))
    valid = np.zeros((n, 3), dtype=bool)
    valid[:, 0] = (scale > EPS) & (p[:, :3] != 0).any(axis=2).all(axis=1)
    unit = np.maximum(scale, EPS)[:, None]
    x = np.zeros((n, WIDTH), dtype=np.float32)
    body = x[:, :21].reshape(n, 7, 3)
    body[:, :, :2] = (p[:, :, :2] - origin[:, None]) / unit[:, None]
    body[:, :, 2] = p[:, :, 3]
    body[~valid[:, 0]] = 0
    for slot in range(2):
        hand = a[:, 132+63*slot:195+63*slot].reshape(n, 21, 3)
        wrist = hand[:, 0]
        size = np.linalg.norm(hand[:, 9, :2] - wrist[:, :2], axis=1)
        ok = valid[:, 0] & (size > EPS)
        valid[:, 1+slot] = ok
        dest = x[:, 21+63*slot:84+63*slot].reshape(n, 21, 3)
        dest[ok, 0, :2] = (wrist[ok, :2] - origin[ok]) / unit[ok]
        dest[ok, 1:] = (hand[ok, 1:] - wrist[ok, None]) / size[ok, None, None]
    x[:, 147:150] = valid
    # 150:153 are reserved interpolation flags, always false for this release.
    if not np.isfinite(x).all():
        raise ValueError("Non-finite features")
    reasons = []
    if n < 10:
        reasons.append("SHORT")
    if valid[:, 0].mean() < 0.60:
        reasons.append("LOW_POSE")
    if not valid[:, 1:].any():
        reasons.append("NO_USABLE_HAND")
    # Deterministic selection by ordinal index, no conversion to elapsed time.
    keep = np.linspace(0, n-1, min(limit, n)).round().astype(np.int64)
    if not reasons and not valid[keep, 1:].any():
        reasons.append("NO_RETAINED_HAND")
    return Sequence(x[keep], valid[keep], keep, None if timestamps is None else timestamps[keep],
                    n, tuple(reasons))


def pad_batch(batch: list[Sequence]):
    """Return features, missing blocks and right padding. True = missing or padded respectively."""
    if not batch or any(item.reasons for item in batch):
        raise ValueError("Empty batch or rejected clip")
    shape = (len(batch), max(len(item.x) for item in batch))
    x = np.zeros((*shape, WIDTH), dtype=np.float32)
    padding = np.ones(shape, dtype=bool)
    missing = np.zeros((*shape, 3), dtype=bool)
    for i, item in enumerate(batch):
        end = len(item.x)
        x[i, :end] = item.x
        padding[i, :end] = False
        missing[i, :end] = ~item.observed
    return x, missing, padding
