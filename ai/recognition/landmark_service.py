"""Local inference service for the landmark-only static sign model (P3).

Training/inference parity: landmark extraction is `training.extract_landmarks.detect_full` (the same
MediaPipe .task files and pose cascade as training) and features are `training.landmark_features.
frame_features`. Nothing here re-implements them. Images are decoded exactly as in training
(cv2 IMREAD_COLOR, BGR->RGB) and are never mirrored: callers must send the camera image as captured
(a mirrored preview must not be what is uploaded).

Startup validation (all must pass, otherwise the service reports `model_unavailable`):
  checkpoint SHA-256, model class, architecture (strict state_dict + parameter count), feature version
  and feature names against the running code, class map against the label map, supporting MediaPipe
  model SHA-256s, calibration file identity, `pretrained_classification_weights == False`.

Nothing is persisted: images, landmarks and results stay in memory for the duration of a request.
"""

from __future__ import annotations

import hashlib
import json
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np
import torch
import yaml

from ai.recognition import policy as pol
from training import landmark_features as lf
from training import preprocess_roi as pr
from training.landmark_model import LandmarkMLP

ROOT = Path(__file__).resolve().parents[2]
# The detector cache is shared by all recognisers in this process.
_DETECTOR_LOCK = threading.Lock()
SLOT_NAMES = {0: "person_left", 1: "person_right"}


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


class InputError(ValueError):
    def __init__(self, code: str, message: str, http_status: int = 422):
        super().__init__(message)
        self.code, self.http_status = code, http_status


@dataclass
class Analysis:
    """Model-independent measurements of one frame plus model outputs (no policy applied)."""
    frame_hw: tuple[int, int]
    pose_detected: bool
    pose_stage: int
    n_hands: int
    slots: dict = field(default_factory=dict)
    handedness: list = field(default_factory=list)
    quality: dict = field(default_factory=dict)
    features: np.ndarray | None = None
    logits: np.ndarray | None = None
    embedding: np.ndarray | None = None
    timing_ms: dict = field(default_factory=dict)


class LandmarkRecognizer:
    def __init__(self, config_path: str | Path = "configs/inference.yaml", device: str | None = None,
                 root: Path = ROOT):
        self.root = Path(root)
        self.cfg = yaml.safe_load(open(self.root / config_path, encoding="utf-8"))
        self.pm = self.cfg["primary_model"]
        self.limits = self.cfg["input_limits"]
        self.errors: list[str] = []
        self.checks: dict[str, bool] = {}
        self.lock = _DETECTOR_LOCK
        self.model = None
        self.calibration: pol.Calibration | None = None
        t0 = time.perf_counter()
        want = device or self.pm.get("device", "cpu")
        if want == "auto":
            want = "cuda" if torch.cuda.is_available() else "cpu"
        if want == "cuda" and not torch.cuda.is_available():
            self.errors.append("device cuda requested but CUDA is not available")
            want = "cpu"
        self.device = torch.device(want)
        self._stage = "checkpoint_valid"
        try:
            self._load_and_validate()
        except Exception:
            # Never expose exception text (which can include absolute file paths).
            self._check(self._stage, False)
        if self.errors:
            self.model = self.calibration = None
            self.labels = []
        self.startup_ms = round((time.perf_counter() - t0) * 1000, 1)

    # ------------------------------------------------------------------ startup validation
    def _check(self, name: str, ok: bool, detail: str = "") -> None:
        self.checks[name] = bool(ok)
        if not ok:
            self.errors.append(f"{name} failed{': ' + detail if detail else ''}")

    def _load_and_validate(self) -> None:
        ck_path = self.root / self.pm["checkpoint"]
        self._check("checkpoint_exists", ck_path.is_file())
        if not ck_path.is_file():
            return
        sha = sha256_file(ck_path)
        self._check("checkpoint_sha256", sha == self.pm["sha256"], f"got {sha[:12]}…")
        if sha != self.pm["sha256"]:
            return                                     # never unpickle an unexpected file
        from torch.torch_version import TorchVersion
        with torch.serialization.safe_globals([TorchVersion]):
            ck = torch.load(ck_path, map_location="cpu", weights_only=True)
        self.ck_sha = sha
        self._check("model_class", ck.get("model_class") == self.pm["model_class"])
        self._check("random_init_declared", ck.get("pretrained_classification_weights") is False)
        self._check("feature_version", ck.get("feature_version") == lf.FEATURE_VERSION == self.pm["feature_version"])
        self._check("feature_names", list(ck.get("feature_names", [])) == lf.FEATURE_NAMES)
        self._check("feature_cols", list(ck.get("feature_cols", [])) == list(range(len(lf.FEATURE_NAMES))))
        self._check("n_in", ck.get("n_in") == len(lf.FEATURE_NAMES))
        self._stage = "label_map_valid"
        label_bytes = (self.root / self.cfg["label_map"]).read_bytes()
        self._check("label_map_sha256", hashlib.sha256(label_bytes).hexdigest() == self.cfg["label_map_sha256"])
        lm = json.loads(label_bytes)
        labels = sorted(lm["labels"])
        cm = ck["class_map"]
        self._check("class_map_labels", cm["labels"] == labels)
        self._check("class_map_sign_ids", cm["sign_id"] == [lm["labels"][k]["sign_id"] for k in labels])
        fields = ("sign_id", "gloss_ms", "english_label", "review_status")
        self._check("label_map_valid", all(isinstance(lm["labels"][k][field], str)
                                           and lm["labels"][k][field].strip()
                                           for k in labels for field in fields))
        self.labels = labels
        self.label_info = {k: lm["labels"][k] for k in labels}
        self.mapping_note = lm.get("note", "")
        self._stage = "architecture_valid"
        model = LandmarkMLP(ck["n_in"], len(labels), tuple(ck["hidden"]), ck["dropout"])
        try:
            model.load_state_dict(ck["model_state"], strict=True)
            self._check("state_dict_strict", True)
        except RuntimeError as e:
            self._check("state_dict_strict", False, str(e)[:200])
            return
        n_params = sum(p.numel() for p in model.parameters())
        self._check("param_count", n_params == self.pm["n_params"], f"{n_params}")
        self._stage = "mediapipe_assets_valid"
        for name in ("pose", "hand"):
            m = self.cfg["supporting_models"][name]
            p = self.root / m["path"]
            self._check(f"mediapipe_{name}_sha256", p.is_file() and sha256_file(p) == m["sha256"])
        self._check("mediapipe_paths_match_training", {
            "pose": self.cfg["supporting_models"]["pose"]["path"], "hand": self.cfg["supporting_models"]["hand"]["path"]}
            == {"pose": pr.POSE_MODEL, "hand": pr.HAND_MODEL})
        self._stage = "calibration_valid"
        cal_path = self.root / self.pm["calibration"]
        self._check("calibration_exists", cal_path.is_file())
        if not cal_path.is_file():
            return
        payload = cal_path.read_bytes()
        data = json.loads(payload)
        self._check("calibration_matches_checkpoint", data["checkpoint_sha256"] == sha)
        self._check("calibration_val_only", data["fitted_on"] == "val")
        self.cal_sha = hashlib.sha256(payload).hexdigest()
        self._check("calibration_sha256", self.cal_sha == self.pm["calibration_sha256"])
        if self.errors:
            return
        self.calibration = pol.Calibration.load(cal_path, n_classes=len(labels),
                                                embedding_dim=model.net[-1].in_features, data=data)
        self._check("calibration_valid", True)
        self._stage = "normalization_valid"
        self.norm_mean = np.asarray(ck["norm_mean"], np.float32)
        self.norm_std = np.asarray(ck["norm_std"], np.float32)
        self._check("normalization_valid", all(v.shape == (ck["n_in"],) and np.isfinite(v).all()
                                               for v in (self.norm_mean, self.norm_std)) and (self.norm_std > 0).all())
        self.disclaimer = ck["disclaimer"]
        self._stage = "model_device_ready"
        model.eval().to(self.device)
        self.model = model
        if not self.errors:
            self._stage = "mediapipe_ready"
            with self.lock:
                pr._load()                             # load MediaPipe once (CPU, XNNPACK)

    def close(self):
        """Release the shared cache safely. Detection can lazily reload it."""
        with self.lock:
            pr.close_landmarkers()

    @property
    def ready(self) -> bool:
        return self.model is not None and self.calibration is not None and not self.errors

    def info(self) -> dict:
        return {"model_id": self.pm["model_id"], "model_class": self.pm["model_class"],
                "checkpoint_sha256": getattr(self, "ck_sha", None), "feature_version": lf.FEATURE_VERSION,
                "landmark_version": self.pm["landmark_version"], "n_params": self.pm["n_params"],
                "classes": [self.label_payload(k) for k in getattr(self, "labels", [])],
                "calibration": self.calibration.public() if self.calibration else None,
                "device": str(self.device), "landmark_device": "cpu (MediaPipe XNNPACK)",
                "ready": self.ready, "startup_checks": self.checks, "startup_errors": self.errors,
                "startup_ms": self.startup_ms,
                "supporting_pretrained_components": ["MediaPipe Pose Landmarker (full)", "MediaPipe Hand Landmarker"],
                "classifier_initialisation": "random (no pretrained classification weights)",
                "status_notice": getattr(self, "disclaimer", None)}

    def label_payload(self, label: str) -> dict:
        i = self.label_info[label]
        return {"sign_id": i["sign_id"], "label_source": label, "gloss_ms": i["gloss_ms"],
                "label_ms": label, "label_en": i["english_label"],
                "mapping_source": "MyWSL2023 folder name (Malay) and paper/Mendeley wording (English)",
                "linguistic_review_status": i["review_status"]}

    # ------------------------------------------------------------------ input
    def decode(self, data: bytes, content_type: str | None) -> np.ndarray:
        if content_type not in self.limits["content_types"]:
            raise InputError("UNSUPPORTED_MEDIA_TYPE", f"content type must be one of {self.limits['content_types']}", 415)
        if not data:
            raise InputError("EMPTY_BODY", "empty request body", 400)
        if len(data) > self.limits["max_bytes"]:
            raise InputError("PAYLOAD_TOO_LARGE", f"image larger than {self.limits['max_bytes']} bytes", 413)
        head = data[:8]
        if not (head.startswith(b"\xff\xd8\xff") or head.startswith(b"\x89PNG\r\n\x1a\n")):
            raise InputError("BAD_IMAGE", "not a JPEG or PNG image", 422)
        bgr = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)   # same flag as training
        if bgr is None:
            raise InputError("BAD_IMAGE", "image could not be decoded", 422)
        h, w = bgr.shape[:2]
        if min(h, w) < self.limits["min_side_px"] or max(h, w) > self.limits["max_side_px"] or h * w > self.limits["max_pixels"]:
            raise InputError("IMAGE_SIZE", f"image size {w}x{h} outside the supported range", 422)
        return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)

    # ------------------------------------------------------------------ analysis
    def analyse(self, rgb: np.ndarray | None, det: dict | None = None, luma: float | None = None) -> Analysis:
        """Landmarks -> quality measurements -> features -> logits. No decision is taken here.

        rgb=None (P5.4 browser landmarks): `det` and the browser's `luma` are required instead of pixels."""
        from training.extract_landmarks import detect_full
        t = {}
        t0 = time.perf_counter()
        if det is None:
            with self.lock:                            # MediaPipe landmarkers are not thread-safe
                det = detect_full(rgb)
        t["landmarks"] = (time.perf_counter() - t0) * 1000
        h, w = rgb.shape[:2] if rgb is not None else det["frame_hw"]
        a = Analysis(frame_hw=(h, w), pose_detected=det["pose"] is not None, pose_stage=det["pose_stage"],
                     n_hands=len(det["hands"]), handedness=[list(x) for x in det["handedness"]])
        a.quality = pol.quality_metrics(rgb, det) if rgb is not None else pol.landmark_quality(det, (h, w), luma)
        if a.pose_detected:
            t1 = time.perf_counter()
            hands = {"img": det["hands"], "world": det["hands_world"], "handedness": det["handedness"]}
            x, finfo = lf.frame_features(det["pose"], hands)
            a.slots = {SLOT_NAMES[s]: int(k) for s, k in finfo["slots"].items()}
            a.quality["hand_assign_dist"] = {SLOT_NAMES[s]: round(v, 3) for s, v in finfo["assign_dist"].items()}
            a.quality.update(pol.pose_metrics(det["pose"], hands, finfo))
            a.features = x
            t["features"] = (time.perf_counter() - t1) * 1000
            t2 = time.perf_counter()
            a.logits, a.embedding = self.forward(x[None])
            a.logits, a.embedding = a.logits[0], a.embedding[0]
            t["classifier"] = (time.perf_counter() - t2) * 1000
        a.timing_ms = {k: round(v, 2) for k, v in t.items()}
        return a

    @torch.no_grad()
    def forward(self, X: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        z = torch.tensor((X - self.norm_mean) / self.norm_std, dtype=torch.float32, device=self.device)
        emb = self.model.net[:-1](z)
        logits = self.model.net[-1](emb)
        return logits.float().cpu().numpy(), emb.float().cpu().numpy()

    # ------------------------------------------------------------------ public entry points
    def recognize_rgb(self, rgb: np.ndarray, top_k: int = 3) -> dict:
        if not self.ready:
            return pol.unavailable(self.errors)
        t0 = time.perf_counter()
        return self._recognize(self.analyse(rgb), t0, top_k)

    def recognize_detection(self, body, top_k: int = 3) -> dict:
        """P5.4: {"detection": {...detect_full fields...}, "luma_mean": float, "source": str} from the browser."""
        from ai.recognition import detection_input as di
        if not self.ready:
            return pol.unavailable(self.errors)
        t0 = time.perf_counter()
        if not isinstance(body, dict) or set(body) != {"detection", "luma_mean", "source"}:
            raise InputError("INVALID_DETECTION", "expected 'detection', 'luma_mean' and 'source'")
        source = di.parse_source(body["source"])
        det = di.parse_detection(body["detection"], self.limits, world=True)
        res = self._recognize(self.analyse(None, det, di.parse_luma(body["luma_mean"])), t0, top_k)
        res["input"] = {"mode": "browser_landmarks", "landmark_source": source, "luma_source": "browser",
                        "pixels_received": False}
        return res

    def _recognize(self, a: Analysis, t0: float, top_k: int) -> dict:
        res = pol.decide(a, self.calibration, top_k=top_k)
        res["prediction"] = self._label(res["prediction"])
        res["candidates"] = [self._label(c) for c in res["candidates"]]
        res["tracking"] = {"pose_detected": a.pose_detected, "pose_stage": a.pose_stage, "n_hands": a.n_hands,
                           "hand_slots": a.slots, "mediapipe_handedness": a.handedness}
        res["quality"] = {k: v for k, v in a.quality.items()}
        res["model"] = {"model_id": self.pm["model_id"], "checkpoint_sha256": self.ck_sha[:16],
                        "feature_version": lf.FEATURE_VERSION, "calibration_id": self.calibration.calibration_id}
        res["experimental_notice"] = self.disclaimer
        res["timing_ms"] = {**a.timing_ms, "total": round((time.perf_counter() - t0) * 1000, 2)}
        return res

    def recognize_bytes(self, data: bytes, content_type: str | None, top_k: int = 3, input_mirrored: bool = False) -> dict:
        """input_mirrored=True: the client captured a mirrored (selfie-preview) image; it is flipped back first."""
        if not self.ready:
            return pol.unavailable(self.errors)
        t0 = time.perf_counter()
        rgb = self.decode(data, content_type)
        if input_mirrored:
            rgb = np.ascontiguousarray(rgb[:, ::-1])
        dec = (time.perf_counter() - t0) * 1000
        res = self.recognize_rgb(rgb, top_k)
        res["input_mirrored_declared"] = bool(input_mirrored)
        res["timing_ms"]["decode"] = round(dec, 2)
        res["timing_ms"]["total"] = round((time.perf_counter() - t0) * 1000, 2)
        return res

    def _label(self, item: dict | None) -> dict | None:
        if item is None:
            return None
        return {**self.label_payload(self.labels[item["class_index"]]), **{k: v for k, v in item.items() if k != "class_index"}}
