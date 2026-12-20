"""P2.1: extract pose + both-hand landmarks for every grouped-r1 RAW frame (no images written).

Uses the P2 preprocessing pipeline unchanged (training/preprocess_roi.py: same MediaPipe .task models,
same pose cascade, hand detection on the full frame) but keeps what the P2 store dropped:
pose z + visibility, pose world landmarks, hand z, hand world landmarks and handedness scores.
x/y are checked against the P2 landmarks.npz (must be identical).

MediaPipe = supporting pretrained landmark detector (labelled); no classifier weights are involved.

Usage:
  .\\.venv\\Scripts\\python.exe -m training.extract_landmarks --workers 4
writes datasets/processed/mywsl2023-v1raw/landmarks-v2/landmarks.npz + extract_meta.json (Git-ignored).
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import numpy as np

from training import preprocess_roi as pr

LANDMARK_VERSION = "mp-pose-hands-full-v2"
NAN33 = np.full((33, 4), np.nan, np.float32)


def detect_full(rgb: np.ndarray) -> dict:
    """Same calls and cascade as preprocess_roi.detect, returning all fields."""
    import mediapipe as mp
    m = pr._load()
    h, w = rgb.shape[:2]
    img = mp.Image(image_format=mp.ImageFormat.SRGB, data=np.ascontiguousarray(rgb))
    rh = m["hand"].detect(img)
    pose, pose_w, stage = None, None, -1
    for i, (conf, pad) in enumerate(pr.POSE_CASCADE):
        py, px = int(round(h * pad)), int(round(w * pad))
        im = img if pad == 0 else mp.Image(image_format=mp.ImageFormat.SRGB, data=np.ascontiguousarray(
            cv2.copyMakeBorder(rgb, py, py, px, px, cv2.BORDER_CONSTANT, value=(0, 0, 0))))
        rp = m[f"pose{conf}"].detect(im)
        if rp.pose_landmarks:
            W, H = w + 2 * px, h + 2 * py
            pose = np.array([[p.x * W - px, p.y * H - py, p.z * W, p.visibility] for p in rp.pose_landmarks[0]], np.float32)
            pose_w = np.array([[p.x, p.y, p.z] for p in rp.pose_world_landmarks[0]], np.float32)
            stage = i
            break
    hands = [np.array([[p.x * w, p.y * h, p.z * w] for p in hl], np.float32) for hl in rh.hand_landmarks]
    hands_w = [np.array([[p.x, p.y, p.z] for p in hl], np.float32) for hl in rh.hand_world_landmarks]
    handed = [(c[0].category_name, float(c[0].score)) for c in rh.handedness]
    return {"pose": pose, "pose_world": pose_w, "pose_stage": stage, "hands": hands, "hands_world": hands_w,
            "handedness": handed, "frame_hw": (h, w)}


def _task(items):
    out = []
    for sid, path in items:
        bgr = cv2.imdecode(np.fromfile(path, np.uint8), cv2.IMREAD_COLOR)
        out.append((sid, detect_full(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))))
    return out


def run(a) -> dict:
    t0 = time.perf_counter()
    rows = []
    for sp in ("train", "val", "test"):
        for r in csv.DictReader(open(Path(a.split_dir) / f"{sp}.csv", encoding="utf-8")):
            if r["modality"] == "image_full_frame":
                rows.append((r["sample_id"], r["relative_path"]))
    chunks = [rows[i:i + 50] for i in range(0, len(rows), 50)]
    det = {}
    with ProcessPoolExecutor(max_workers=a.workers) as ex:
        for i, res in enumerate(ex.map(_task, chunks)):
            det.update(dict(res))
            print(f"  {min((i + 1) * 50, len(rows))}/{len(rows)}  {time.perf_counter() - t0:.0f}s", flush=True)
    ids = sorted(det)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    hands_json = [json.dumps({"img": [h.tolist() for h in det[s]["hands"]], "world": [h.tolist() for h in det[s]["hands_world"]],
                              "handedness": det[s]["handedness"]}) for s in ids]
    np.savez_compressed(out / "landmarks.npz", ids=np.array(ids),
                        pose=np.stack([det[s]["pose"] if det[s]["pose"] is not None else NAN33 for s in ids]),
                        pose_world=np.stack([det[s]["pose_world"] if det[s]["pose_world"] is not None else NAN33[:, :3] for s in ids]),
                        pose_stage=np.array([det[s]["pose_stage"] for s in ids]),
                        frame_hw=np.array([det[s]["frame_hw"] for s in ids]), hands=np.array(hands_json))
    # consistency with the P2 store (x, y must match)
    v1 = np.load(Path(a.p2_dir) / "landmarks.npz")
    idx = {s: i for i, s in enumerate(v1["ids"])}
    dp, dh, n_hand_mismatch = 0.0, 0.0, 0
    for s in ids:
        p1 = v1["pose"][idx[s]]
        p2 = det[s]["pose"]
        if p2 is not None and not np.isnan(p1).all():
            dp = max(dp, float(np.abs(p1[:, :2] - p2[:, :2]).max()))
        h1 = [np.array(h) for h in json.loads(str(v1["hands"][idx[s]]))]
        if len(h1) != len(det[s]["hands"]):
            n_hand_mismatch += 1
        else:
            for x1, x2 in zip(h1, det[s]["hands"]):
                dh = max(dh, float(np.abs(x1 - x2[:, :2]).max()))
    meta = {"landmark_version": LANDMARK_VERSION, "n_frames": len(ids),
            "pose_detected": int(sum(det[s]["pose"] is not None for s in ids)),
            "hands_count_hist": {k: int(sum(len(det[s]["hands"]) == k for s in ids)) for k in (0, 1, 2)},
            "consistency_with_p2": {"max_abs_pose_xy_px": dp, "max_abs_hand_xy_px": dh, "frames_hand_count_mismatch": n_hand_mismatch},
            "pipeline": "training/preprocess_roi.py models + POSE_CASCADE %s; hands on full frame, num_hands=2" % (pr.POSE_CASCADE,),
            "model_sha256": {k: hashlib.sha256(Path(v).read_bytes()).hexdigest() for k, v in
                             {"pose": pr.POSE_MODEL, "hand": pr.HAND_MODEL}.items()},
            "wall_seconds": round(time.perf_counter() - t0, 1), "workers": a.workers,
            "note": "MediaPipe = supporting pretrained landmark detectors; no images stored"}
    (out / "extract_meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    return meta


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Extract full MediaPipe landmarks (P2.1)")
    ap.add_argument("--split-dir", default="datasets/splits/mywsl2023-v1raw-grouped-r1")
    ap.add_argument("--p2-dir", default="datasets/processed/mywsl2023-v1raw/raw-upperbody-facepix-v1")
    ap.add_argument("--out", default="datasets/processed/mywsl2023-v1raw/landmarks-v2")
    ap.add_argument("--workers", type=int, default=4)
    print(json.dumps(run(ap.parse_args(argv)), indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
