"""P2.1 landmark features (feature_version lm-bodyrel-v1). No pixels, no crop geometry, no face shape.

Coordinate frame: origin = shoulder midpoint, unit = rotation-robust body scale (preprocess_roi.body_scale),
image axes kept (x right, y down; NO mirroring, D029). Everything is expressed relative to the body, so the
absolute camera distance, frame position and padding do not enter the features.

Hand slots are anatomical, from the pose: slot 0 = the person's LEFT hand (pose wrist 15), slot 1 = the
person's RIGHT hand (pose wrist 16). Detected hands are assigned to slots by wrist distance. The MediaPipe
handedness label/score is kept as a feature (its convention on non-mirrored images is reported, not assumed).

Per frame (176 values + 2 hand-present masks, which are themselves features):
  body       26  nose, shoulders, elbows, wrists, pose hand points 17-22 (x, y); body-relative
  per hand slot (x2, 75 each):
    present     1  hand landmarks detected and assigned to this slot (missing-landmark mask)
    shape      63  21 landmarks (x, y, z) relative to the wrist / hand size; NOT rotated (orientation kept)
    orient      2  (cos, sin) of wrist -> middle-finger MCP in the image plane
    normal      3  palm normal from hand world landmarks (unit vector)
    size        1  hand size / body scale
    handed      1  MediaPipe P(label == "Right") (0.5 when the hand is missing)
    position    4  wrist and index fingertip, body-relative
Missing hand -> all its values 0 and present = 0.
Excluded on purpose: pixel values, ROI/frame geometry (px sizes, padding, frame edges, pose cascade stage),
pose visibility, face landmarks other than the nose, metric body dimensions (pose world).
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from training.preprocess_roi import body_scale

FEATURE_VERSION = "lm-bodyrel-v1"
BODY_IDS = [0, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22]
POSE_WRIST = {0: 15, 1: 16}
HAND_DIM = 75


def _names() -> list[str]:
    n = [f"body_{p}_{a}" for p in BODY_IDS for a in "xy"]
    for s, side in ((0, "L"), (1, "R")):
        n += [f"{side}_present"]
        n += [f"{side}_shape_{k}_{a}" for k in range(21) for a in "xyz"]
        n += [f"{side}_orient_{a}" for a in ("cos", "sin")]
        n += [f"{side}_normal_{a}" for a in "xyz"]
        n += [f"{side}_size", f"{side}_handed"]
        n += [f"{side}_pos_{p}_{a}" for p in ("wrist", "index_tip") for a in "xy"]
    return n


FEATURE_NAMES = _names()
GROUPS = {
    "body": [i for i, n in enumerate(FEATURE_NAMES) if n.startswith("body_")],
    "hand_present": [i for i, n in enumerate(FEATURE_NAMES) if n.endswith("_present")],
    "hand_shape": [i for i, n in enumerate(FEATURE_NAMES) if "_shape_" in n or "_orient_" in n or "_normal_" in n],
    "hand_position": [i for i, n in enumerate(FEATURE_NAMES) if "_pos_" in n or n.endswith("_size")],
    "handedness": [i for i, n in enumerate(FEATURE_NAMES) if n.endswith("_handed")],
}
FEATURE_SETS = {
    "full": ["body", "hand_present", "hand_shape", "hand_position", "handedness"],
    "body_only": ["body"],
    "hands_only": ["hand_present", "hand_shape", "hand_position", "handedness"],
    "hand_shape_only": ["hand_present", "hand_shape"],
    "hand_position_only": ["hand_present", "hand_position"],
}


def feature_index(feature_set: str) -> np.ndarray:
    return np.array(sorted(i for g in FEATURE_SETS[feature_set] for i in GROUPS[g]))


def load_landmarks(path: str) -> dict:
    """Materialise the npz once (lazy npz access decompresses on every lookup)."""
    z = np.load(path)
    ids = [str(s) for s in z["ids"]]
    hands = [json.loads(str(h)) for h in z["hands"]]
    return {"ids": ids, "index": {s: i for i, s in enumerate(ids)}, "pose": np.array(z["pose"]),
            "pose_stage": np.array(z["pose_stage"]), "frame_hw": np.array(z["frame_hw"]), "hands": hands}


def assign_hands(pose: np.ndarray, hands_img: list) -> dict[int, int]:
    """Map slot -> detected-hand index, by distance between hand wrist and pose wrists."""
    if not hands_img:
        return {}
    pw = {s: pose[POSE_WRIST[s], :2] for s in (0, 1)}
    d = [[float(np.linalg.norm(np.asarray(h)[0, :2] - pw[s])) for s in (0, 1)] for h in hands_img]
    if len(hands_img) == 1:
        return {int(np.argmin(d[0])): 0}
    a, b = d[0][0] + d[1][1], d[0][1] + d[1][0]
    return {0: 0, 1: 1} if a <= b else {0: 1, 1: 0}


def frame_features(pose: np.ndarray, hands: dict) -> tuple[np.ndarray, dict]:
    """pose: (33, 4) image px (x, y, z, vis). hands: {"img", "world", "handedness"}. Returns (176,), info."""
    sc = body_scale(pose)
    origin = (pose[11, :2] + pose[12, :2]) / 2
    rel = lambda p: (np.asarray(p)[..., :2] - origin) / sc            # noqa: E731
    f = [rel(pose[BODY_IDS]).ravel()]
    slots = assign_hands(pose, hands["img"])
    info = {"slots": slots, "assign_dist": {}}
    for s in (0, 1):
        v = np.zeros(HAND_DIM, np.float32)
        if s in slots:
            k = slots[s]
            h = np.asarray(hands["img"][k], np.float32)
            hw = np.asarray(hands["world"][k], np.float32)
            size = float(np.linalg.norm(h[9, :2] - h[0, :2])) + 1e-6
            shape = (h - h[0]) / size
            o = (h[9, :2] - h[0, :2]) / size
            nrm = np.cross(hw[5] - hw[0], hw[17] - hw[0])
            nrm = nrm / (np.linalg.norm(nrm) + 1e-9)
            lab, score = hands["handedness"][k]
            p_right = score if lab == "Right" else 1 - score
            v = np.concatenate([[1.0], shape.ravel(), o, nrm, [size / sc], [p_right],
                                rel(h[0]), rel(h[8])]).astype(np.float32)
            info["assign_dist"][s] = float(np.linalg.norm(h[0, :2] - pose[POSE_WRIST[s], :2]) / sc)
        else:
            v[1 + 63 + 2 + 3 + 1] = 0.5                                   # handedness unknown
        f.append(v)
    out = np.concatenate(f).astype(np.float32)
    assert out.shape[0] == len(FEATURE_NAMES)
    return out, info


def build_matrix(lm: dict, sample_ids: list[str]) -> tuple[np.ndarray, list[str], list[dict]]:
    """Features for frames that have a pose; returns (X, kept_ids, infos)."""
    X, kept, infos = [], [], []
    for s in sample_ids:
        i = lm["index"][s]
        pose = lm["pose"][i]
        if np.isnan(pose).all():
            continue
        x, info = frame_features(pose, lm["hands"][i])
        X.append(x)
        kept.append(s)
        infos.append(info)
    return np.stack(X), kept, infos


def save_spec(path: Path) -> None:
    path.write_text(json.dumps({"feature_version": FEATURE_VERSION, "n_features": len(FEATURE_NAMES),
                                "feature_names": FEATURE_NAMES, "groups": {k: len(v) for k, v in GROUPS.items()},
                                "feature_sets": FEATURE_SETS, "doc": __doc__}, indent=2), encoding="utf-8")
