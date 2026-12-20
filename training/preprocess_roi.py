"""Upper-body ROI preprocessing with uniform face pixelation (feature_version raw-upperbody-facepix-v1).

Supporting pretrained components (labelled, not part of the BIM classifier): MediaPipe Pose Landmarker
(full) and Hand Landmarker, checksums in docs/ENVIRONMENT.md. The same `process_frame` function is
meant to run on RAW training frames and on webcam frames, with the same constants.

Rules (identical for every frame and class):
  Scale s = max(2-D shoulder distance, nose-to-shoulder-centre distance / NOSE_TO_SHOULDER_RATIO);
        the second term keeps the scale stable when the signer turns to profile (shoulders overlap).
  ROI   square, side = ROI_SIDE * s, centre x = midpoint of shoulder centre and nose, centre y =
        shoulder centre + ROI_DY * s. Outside-frame areas are padded with PAD_VALUE.
  Face  ellipse from pose face points: centre at the nose shifted up by FACE_DY * fw, axes
        FACE_W * fw / FACE_H * fw, fw = ear-to-ear distance (pose 7, 8; falls back to 0.45 * sw).
        Pixelated with blocks of fw / FACE_BLOCKS.
  Hands protected from pixelation: convex hull of each detected hand (21 landmarks) and of the pose
        hand points (15-22), dilated by HAND_MARGIN * sw. Fingers are never pixelated, even when the
        hand is in front of the face.
  Pose  detection cascade (same for every frame): confidence 0.5 -> confidence 0.2 -> 0.2 on the frame
        padded by 25% -> 50% per side (helps signers close to the camera). The stage is recorded in
        the QC. Frames with no pose after the cascade are excluded (reported per class).
No input flip. Source files are only read.

CLI:
  .\\.venv\\Scripts\\python.exe -m training.preprocess_roi --split-dir datasets/splits/mywsl2023-v1raw-grouped-r1 ^
      --out datasets/processed/mywsl2023-v1raw/raw-upperbody-facepix-v1 --workers 4
writes <out>/images/<sample_id>.png (128x128 pixelated), <out>/images_nopix/<sample_id>.png (128x128,
control only), <out>/landmarks.npz, <out>/qc.csv, <out>/spec.json.
"""

from __future__ import annotations

import argparse
import atexit
from contextlib import ExitStack
import csv
import hashlib
import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import numpy as np

FEATURE_VERSION = "raw-upperbody-facepix-v1"
NOSE_TO_SHOULDER_RATIO = 0.577   # median nose-to-shoulder-centre / shoulder width, frontal TRAIN frames only
EAR_TO_SHOULDER_RATIO = 0.388    # median ear-to-ear / shoulder width, frontal TRAIN frames only
POSE_MODEL = "models/mediapipe/pose_landmarker_full.task"
HAND_MODEL = "models/mediapipe/hand_landmarker.task"
OUT_SIZE = 128
ROI_SIDE = 2.8
ROI_DY = 0.10
PAD_VALUE = 0
FACE_W, FACE_H, FACE_DY = 1.25, 1.65, 0.10
FACE_BLOCKS = 7
HAND_MARGIN = 0.06
POSE_CASCADE = [(0.5, 0.0), (0.2, 0.0), (0.2, 0.25), (0.2, 0.5)]     # (confidence, pad fraction)
FACE_IDS = list(range(0, 11))
POSE_HAND_IDS = list(range(15, 23))

_models = {}


def spec() -> dict:
    return {"feature_version": FEATURE_VERSION, "out_size": OUT_SIZE, "roi_side_x_scale": ROI_SIDE,
            "roi_dy_x_scale": ROI_DY, "scale": "max(shoulder_dist, nose_to_shoulder_mid / %.3f)" % NOSE_TO_SHOULDER_RATIO,
            "roi_centre_x": "mean(shoulder_mid_x, nose_x)", "min_face_width_x_scale": EAR_TO_SHOULDER_RATIO, "pad_value": PAD_VALUE, "face_ellipse_w_h_dy_x_earwidth": [FACE_W, FACE_H, FACE_DY],
            "face_blocks": FACE_BLOCKS, "hand_protect_margin_x_shoulder": HAND_MARGIN, "colour": "RGB uint8",
            "flip": "none", "resize": "INTER_AREA", "pose_cascade_conf_pad": POSE_CASCADE,
            "supporting_models": {"pose": POSE_MODEL, "hand": HAND_MODEL},
            "note": "MediaPipe = supporting pretrained landmark detectors; the classifier is trained from random weights"}


def close_landmarkers():
    """Close native resources while MediaPipe's Python runtime is still alive."""
    with ExitStack() as cleanup:
        for model in _models.values():
            cleanup.callback(model.close)
        _models.clear()


atexit.register(close_landmarkers)


def _load():
    if not _models:
        os.environ.setdefault("GLOG_minloglevel", "2")
        from mediapipe.tasks.python import BaseOptions, vision
        try:
            for conf in sorted({c for c, _ in POSE_CASCADE}):
                _models[f"pose{conf}"] = vision.PoseLandmarker.create_from_options(vision.PoseLandmarkerOptions(
                    base_options=BaseOptions(model_asset_path=POSE_MODEL), running_mode=vision.RunningMode.IMAGE,
                    num_poses=1, min_pose_detection_confidence=conf, min_pose_presence_confidence=conf))
            _models["hand"] = vision.HandLandmarker.create_from_options(vision.HandLandmarkerOptions(
                base_options=BaseOptions(model_asset_path=HAND_MODEL), running_mode=vision.RunningMode.IMAGE, num_hands=2))
        except Exception:
            close_landmarkers()
            raise
    return _models


def detect(rgb: np.ndarray) -> dict:
    import mediapipe as mp
    m = _load()
    h, w = rgb.shape[:2]
    img = mp.Image(image_format=mp.ImageFormat.SRGB, data=np.ascontiguousarray(rgb))
    rh = m["hand"].detect(img)
    pose, stage = None, -1
    for i, (conf, pad) in enumerate(POSE_CASCADE):
        py, px = int(round(h * pad)), int(round(w * pad))
        im = img if pad == 0 else mp.Image(image_format=mp.ImageFormat.SRGB, data=np.ascontiguousarray(
            cv2.copyMakeBorder(rgb, py, py, px, px, cv2.BORDER_CONSTANT, value=(0, 0, 0))))
        rp = m[f"pose{conf}"].detect(im)
        if rp.pose_landmarks:
            W, H = w + 2 * px, h + 2 * py
            pose = np.array([[p.x * W - px, p.y * H - py, p.visibility] for p in rp.pose_landmarks[0]], np.float32)
            stage = i
            break
    hands = [np.array([[p.x * w, p.y * h] for p in hl], np.float32) for hl in rh.hand_landmarks]
    handed = [c[0].category_name for c in rh.handedness]
    return {"pose": pose, "hands": hands, "handedness": handed, "pose_stage": stage}


def body_scale(pose: np.ndarray) -> float:
    l, r = pose[11, :2], pose[12, :2]
    mid = (l + r) / 2
    return float(max(np.linalg.norm(l - r), np.linalg.norm(pose[0, :2] - mid) / NOSE_TO_SHOULDER_RATIO))


def roi_box(pose: np.ndarray) -> tuple[float, float, float, float]:
    """Return (x, y, side, scale) of the square ROI in frame pixels."""
    sc = body_scale(pose)
    mid = (pose[11, :2] + pose[12, :2]) / 2
    cx = (mid[0] + pose[0, 0]) / 2
    cy = mid[1] + ROI_DY * sc
    side = ROI_SIDE * sc
    return float(cx - side / 2), float(cy - side / 2), side, sc


def _hand_protect_mask(shape, det, sw) -> np.ndarray:
    mask = np.zeros(shape[:2], np.uint8)
    polys = [hl for hl in det["hands"]]
    if det["pose"] is not None:
        polys += [det["pose"][[15, 17, 19, 21], :2], det["pose"][[16, 18, 20, 22], :2]]
    for pts in polys:
        hull = cv2.convexHull(np.round(pts).astype(np.int32))
        cv2.fillConvexPoly(mask, hull, 1)
    k = max(int(round(HAND_MARGIN * sw)), 1)
    return cv2.dilate(mask, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * k + 1, 2 * k + 1)))


def face_mask(shape, pose, sw) -> np.ndarray:
    fw = max(float(np.linalg.norm(pose[7, :2] - pose[8, :2])), EAR_TO_SHOULDER_RATIO * sw)   # sw = body scale
    cx, cy = pose[0, 0], pose[0, 1] - FACE_DY * fw
    mask = np.zeros(shape[:2], np.uint8)
    cv2.ellipse(mask, (int(cx), int(cy)), (max(int(FACE_W * fw / 2), 1), max(int(FACE_H * fw / 2), 1)), 0, 0, 360, 1, -1)
    return mask, fw


def pixelate(rgb: np.ndarray, mask: np.ndarray, block: int) -> np.ndarray:
    if mask.sum() == 0:
        return rgb
    h, w = rgb.shape[:2]
    small = cv2.resize(rgb, (max(w // block, 1), max(h // block, 1)), interpolation=cv2.INTER_AREA)
    big = cv2.resize(small, (w, h), interpolation=cv2.INTER_NEAREST)
    out = rgb.copy()
    out[mask.astype(bool)] = big[mask.astype(bool)]
    return out


def crop_square(rgb: np.ndarray, x: float, y: float, side: float) -> tuple[np.ndarray, float]:
    h, w = rgb.shape[:2]
    x0, y0, s = int(round(x)), int(round(y)), int(round(side))
    pad = max(0, -x0, -y0, x0 + s - w, y0 + s - h)
    if pad:
        rgb = cv2.copyMakeBorder(rgb, pad, pad, pad, pad, cv2.BORDER_CONSTANT, value=(PAD_VALUE,) * 3)
        x0, y0 = x0 + pad, y0 + pad
    crop = rgb[y0:y0 + s, x0:x0 + s]
    inside = (min(x + side, w) - max(x, 0)) * (min(y + side, h) - max(y, 0)) / (side * side)
    return crop, float(max(inside, 0.0))


def process_frame(rgb: np.ndarray, det: dict | None = None) -> dict:
    """Return {'ok', 'roi', 'roi_nopix', 'qc', 'det'}; the same call is used for webcam frames."""
    det = det or detect(rgb)
    qc = {"pose_detected": det["pose"] is not None, "pose_stage": det.get("pose_stage", 0), "n_hands": len(det["hands"])}
    if det["pose"] is None:
        return {"ok": False, "roi": None, "roi_nopix": None, "qc": qc, "det": det}
    pose = det["pose"]
    x, y, side, sw = roi_box(pose)
    fmask, fw = face_mask(rgb.shape, pose, sw)
    protect = _hand_protect_mask(rgb.shape, det, sw)
    pmask = fmask & (1 - protect)
    pix = pixelate(rgb, pmask, max(int(round(fw / FACE_BLOCKS)), 2))
    crop_p, inside = crop_square(pix, x, y, side)
    crop_n, _ = crop_square(rgb, x, y, side)
    roi = cv2.resize(crop_p, (OUT_SIZE, OUT_SIZE), interpolation=cv2.INTER_AREA)
    roi_n = cv2.resize(crop_n, (OUT_SIZE, OUT_SIZE), interpolation=cv2.INTER_AREA)
    hand_pts = np.concatenate(det["hands"]) if det["hands"] else np.zeros((0, 2), np.float32)
    pose_hand = pose[POSE_HAND_IDS, :2]

    def frac_in(pts):
        if len(pts) == 0:
            return ""
        ok = (pts[:, 0] >= x) & (pts[:, 0] < x + side) & (pts[:, 1] >= y) & (pts[:, 1] < y + side)
        return round(float(ok.mean()), 4)

    hp = np.round(hand_pts).astype(int)
    on_pix = ""
    if len(hp):
        valid = (hp[:, 0] >= 0) & (hp[:, 0] < rgb.shape[1]) & (hp[:, 1] >= 0) & (hp[:, 1] < rgb.shape[0])
        on_pix = round(float(pmask[hp[valid, 1], hp[valid, 0]].mean()) if valid.any() else 0.0, 4)
    qc.update({
        "body_scale_px": round(sw, 1), "shoulder_px": round(float(np.linalg.norm(pose[11, :2] - pose[12, :2])), 1), "shoulder_visibility_min": round(float(pose[[11, 12], 2].min()), 3),
        "roi_side_px": round(side, 1), "roi_inside_frame_share": round(inside, 4),
        "hand_landmarks_in_roi": frac_in(hand_pts), "pose_hand_points_in_roi": frac_in(pose_hand),
        "hand_landmarks_on_pixelated": on_pix,
        "hand_face_overlap_px": int((fmask & protect).sum()), "face_pixelated_px": int(pmask.sum()),
    })
    return {"ok": True, "roi": roi, "roi_nopix": roi_n, "qc": qc, "det": det}


def _task(items):
    out = []
    for sid, path, out_dir in items:
        bgr = cv2.imdecode(np.fromfile(path, np.uint8), cv2.IMREAD_COLOR)
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        r = process_frame(rgb)
        if r["ok"]:
            for sub, im in (("images", r["roi"]), ("images_nopix", r["roi_nopix"])):
                cv2.imencode(".png", cv2.cvtColor(im, cv2.COLOR_RGB2BGR))[1].tofile(str(Path(out_dir) / sub / f"{sid}.png"))
        det = r["det"]
        lm = {"pose": det["pose"] if det["pose"] is not None else np.zeros((0, 3), np.float32),
              "hands": [h for h in det["hands"]], "handedness": det["handedness"]}
        out.append((sid, r["ok"], r["qc"], lm))
    return out


def run(a) -> dict:
    t0 = time.perf_counter()
    out = Path(a.out)
    for sub in ("images", "images_nopix"):
        (out / sub).mkdir(parents=True, exist_ok=True)
    rows = []
    for sp in ("train", "val", "test"):
        for r in csv.DictReader(open(Path(a.split_dir) / f"{sp}.csv", encoding="utf-8")):
            if r["modality"] == "image_full_frame":
                rows.append((r["sample_id"], r["relative_path"], sp, r["source_label"]))
    meta = {sid: (sp, lab) for sid, _, sp, lab in rows}
    items = [(sid, p, str(out)) for sid, p, _, _ in rows]
    chunks = [items[i:i + 50] for i in range(0, len(items), 50)]
    qc_rows, lms = [], {}
    with ProcessPoolExecutor(max_workers=a.workers) as ex:
        for i, res in enumerate(ex.map(_task, chunks)):
            for sid, ok, qc, lm in res:
                sp, lab = meta[sid]
                qc_rows.append({"sample_id": sid, "split": sp, "source_label": lab, "ok": int(ok), **qc})
                lms[sid] = lm
            print(f"  {min((i + 1) * 50, len(items))}/{len(items)}  {time.perf_counter() - t0:.0f}s", flush=True)
    qc_rows.sort(key=lambda r: r["sample_id"])
    fields = sorted({k for r in qc_rows for k in r}, key=lambda k: list(qc_rows[-1].keys()).index(k)
                    if k in qc_rows[-1] else 99)
    with open(out / "qc.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(qc_rows)
    ids = sorted(lms)
    np.savez_compressed(out / "landmarks.npz", ids=np.array(ids),
                        pose=np.array([lms[s]["pose"] if len(lms[s]["pose"]) else np.full((33, 3), np.nan, np.float32) for s in ids]),
                        hands=np.array([json.dumps([h.tolist() for h in lms[s]["hands"]]) for s in ids]),
                        handedness=np.array([json.dumps(lms[s]["handedness"]) for s in ids]))
    sp_ = spec()
    sp_["model_sha256"] = {k: hashlib.sha256(Path(v).read_bytes()).hexdigest() for k, v in sp_["supporting_models"].items()}
    sp_["source_split_dir"] = Path(a.split_dir).as_posix()
    sp_["wall_seconds"] = round(time.perf_counter() - t0, 1)
    (out / "spec.json").write_text(json.dumps(sp_, indent=2), encoding="utf-8")
    return {"frames": len(qc_rows), "ok": sum(r["ok"] for r in qc_rows), "wall_seconds": sp_["wall_seconds"]}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Upper-body ROI + uniform face pixelation")
    ap.add_argument("--split-dir", default="datasets/splits/mywsl2023-v1raw-grouped-r1")
    ap.add_argument("--out", default=f"datasets/processed/mywsl2023-v1raw/{FEATURE_VERSION}")
    ap.add_argument("--workers", type=int, default=4)
    print(json.dumps(run(ap.parse_args(argv)), indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
