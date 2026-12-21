"""Local inference service for isolated dynamic clips with GRU v0.2 (P5.3). Separate from the static path.

Parity: rows are built by `training.temporal_features.from_detection` from the same `detect_full`
MediaPipe calls as the static service, and features by `encode` / `pad_batch` exactly as in P5.2 training
(ordinal rows, at most 128 retained with endpoints, no interpolation, no invented frame rate). Startup
refuses to serve unless the encoder and model source files hash to the values recorded at selection.

Capture timestamps, when supplied, are checked (strictly increasing) and used only for capture-quality
gates and reporting. They are never fed to the model. Nothing is stored: images, rows and results stay
in memory for one request.
"""
from __future__ import annotations

import hashlib
import json
import time
from pathlib import Path

import cv2
import numpy as np
import torch
import yaml
from torch.nn.utils.rnn import pack_padded_sequence

from ai.recognition import temporal_policy as tp
from ai.recognition.landmark_service import _DETECTOR_LOCK, ROOT, InputError, sha256_file
from training import preprocess_roi as pr
from training import temporal_features as tf
from training.temporal_models import PilotModel

NOTICE = ("Experimental, signer-unverified isolated dynamic sign classifier (8 BIM-SIGN Pose glosses, "
          "CC BY-NC 4.0, non-commercial research). Not a translator; weak evidence of temporal-order use.")


def decode_image(data: bytes, content_type: str | None, limits: dict) -> np.ndarray:
    """Same decoding and limits as the static service (cv2 IMREAD_COLOR, BGR->RGB)."""
    if content_type not in limits["content_types"]:
        raise InputError("UNSUPPORTED_MEDIA_TYPE", f"content type must be one of {limits['content_types']}", 415)
    if not data:
        raise InputError("EMPTY_BODY", "empty request body", 400)
    if len(data) > limits["max_bytes"]:
        raise InputError("PAYLOAD_TOO_LARGE", f"image larger than {limits['max_bytes']} bytes", 413)
    if not (data[:3] == b"\xff\xd8\xff" or data[:8] == b"\x89PNG\r\n\x1a\n"):
        raise InputError("BAD_IMAGE", "not a JPEG or PNG image", 422)
    bgr = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
    if bgr is None:
        raise InputError("BAD_IMAGE", "image could not be decoded", 422)
    h, w = bgr.shape[:2]
    if min(h, w) < limits["min_side_px"] or max(h, w) > limits["max_side_px"] or h * w > limits["max_pixels"]:
        raise InputError("IMAGE_SIZE", f"image size {w}x{h} outside the supported range", 422)
    return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)


def embed(model: PilotModel, x: torch.Tensor, padding: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """GRU forward exposing the final hidden state. Must equal PilotModel.forward (checked at startup)."""
    lengths = (~padding).sum(1)
    h = model.project(x.masked_fill(padding[..., None], 0)).masked_fill(padding[..., None], 0)
    _, state = model.rnn(pack_padded_sequence(h, lengths.cpu(), batch_first=True, enforce_sorted=False))
    emb = state[-1]
    hands = x[..., 148:150].bool().any(-1) & ~padding
    return model.head(emb), emb, ~hands.any(1)


class TemporalRecognizer:
    def __init__(self, config_path: str | Path = "configs/dynamic_inference.yaml", root: Path = ROOT):
        self.root = Path(root)
        self.errors: list[str] = []
        self.checks: dict[str, bool] = {}
        self.model = self.calibration = None
        self.labels: list[dict] = []
        self.lock = _DETECTOR_LOCK
        t0 = time.perf_counter()
        self._stage = "config_valid"
        try:
            self.cfg = yaml.safe_load(open(self.root / config_path, encoding="utf-8"))
            self.dm = self.cfg["dynamic_model"]
            self.limits = self.cfg["input_limits"]
            self._load_and_validate()
        except Exception:                               # never expose paths or exception text
            self._check(self._stage, False)
        if self.errors:
            self.model = self.calibration = None
        self.startup_ms = round((time.perf_counter() - t0) * 1000, 1)

    # ---------------------------------------------------------------- startup validation
    def _check(self, name: str, ok: bool) -> None:
        self.checks[name] = bool(ok)
        if not ok:
            self.errors.append(f"{name} failed")

    def _pinned(self, rel: str, sha: str, name: str) -> bytes | None:
        p = self.root / rel
        ok = p.is_file()
        self._check(f"{name}_exists", ok)
        if not ok:
            return None
        raw = p.read_bytes()
        good = hashlib.sha256(raw).hexdigest() == sha
        self._check(f"{name}_sha256", good)
        return raw if good else None

    def _load_and_validate(self) -> None:
        dm = self.dm
        self._stage = "checkpoint_valid"
        ck = self._pinned(dm["checkpoint"], dm["sha256"], "checkpoint")
        meta_raw = self._pinned(dm["metadata"], dm["metadata_sha256"], "metadata")
        if ck is None or meta_raw is None:
            return                                      # never unpickle an unexpected file
        meta = json.loads(meta_raw)
        self._check("metadata_matches_checkpoint", meta["sha256"] == dm["sha256"])
        self._check("model_kind", meta["kind"] == dm["kind"] == "gru")
        self._check("feature_version", meta["features"] == tf.VERSION == dm["feature_version"])
        self._check("feature_width", meta["width"] == tf.WIDTH == 153)
        self._check("encoder_source_sha256", sha256_file(self.root / "training/temporal_features.py")
                    == meta["encoder_sha256"] == dm["encoder_sha256"])
        self._check("model_source_sha256", sha256_file(self.root / "training/temporal_models.py")
                    == meta["model_sha256"] == dm["model_code_sha256"])
        self._check("split_lock", meta["lock"] == dm["split_lock"])
        self._stage = "labels_valid"
        lab_raw = self._pinned(dm["labels"], dm["labels_sha256"], "labels")
        if lab_raw is None:
            return
        lab = json.loads(lab_raw)
        self._check("class_map", [x["label_source"] for x in lab["labels"]] == list(meta["classes"])
                    and [x["class_index"] for x in lab["labels"]] == list(range(len(meta["classes"]))))
        self._check("labels_complete", all(isinstance(x.get(k), str) and x[k].strip() for x in lab["labels"]
                                           for k in ("sign_id", "label_ms", "label_en", "linguistic_review_status")))
        self.labels, self.label_meta = lab["labels"], {k: v for k, v in lab.items() if k != "labels"}
        self._stage = "architecture_valid"
        import io
        state = torch.load(io.BytesIO(ck), map_location="cpu", weights_only=True)
        model = PilotModel("gru")
        model.load_state_dict(state, strict=True)
        self._check("state_dict_strict", True)
        self._check("param_count", sum(p.numel() for p in model.parameters()) == dm["n_params"])
        self._check("n_classes", model.head[-1].out_features == len(self.labels))
        model.eval()
        self._stage = "forward_parity"
        g = torch.Generator().manual_seed(0)
        x = torch.randn(3, 20, tf.WIDTH, generator=g)
        x[..., 147:150] = 1.0
        pad = torch.zeros(3, 20, dtype=torch.bool)
        pad[1, 15:] = True
        pad[2, 11:] = True
        with torch.no_grad():
            ref, rej = model(x, pad)
            got, _, rej2 = embed(model, x, pad)
        self._check("forward_parity", torch.equal(ref, got) and torch.equal(rej, rej2))
        self._stage = "mediapipe_assets_valid"
        for name in ("pose", "hand"):
            m = self.cfg["supporting_models"][name]
            p = self.root / m["path"]
            self._check(f"mediapipe_{name}_sha256", p.is_file() and sha256_file(p) == m["sha256"])
        self._check("mediapipe_paths_match_training", self.cfg["supporting_models"]["pose"]["path"] == pr.POSE_MODEL
                    and self.cfg["supporting_models"]["hand"]["path"] == pr.HAND_MODEL)
        self._stage = "calibration_valid"
        cal_raw = self._pinned(dm["calibration"], dm["calibration_sha256"], "calibration")
        if cal_raw is None:
            return
        data = json.loads(cal_raw)
        self._check("calibration_matches_checkpoint", data["checkpoint_sha256"] == dm["sha256"])
        self._check("calibration_no_test", data["test_split_used"] is False and "val" in data["fitted_on"])
        ood_path = (self.root / dm["calibration"]).parent / data["ood_stats"]
        if self.errors:
            return
        self.calibration = tp.Calibration.load(self.root / dm["calibration"], data,
                                               sha256_file(ood_path) if ood_path.is_file() else "",
                                               model.head[-1].in_features, len(self.labels))
        self._check("calibration_valid", True)
        self.ck_sha = dm["sha256"]
        if not self.errors:
            self.model = model
            self._stage = "mediapipe_ready"
            with self.lock:
                pr._load()

    def close(self):
        with self.lock:
            pr.close_landmarkers()

    @property
    def ready(self) -> bool:
        return self.model is not None and self.calibration is not None and not self.errors

    def info(self) -> dict:
        return {"model_id": self.dm.get("model_id") if hasattr(self, "dm") else None, "model_class": "PilotModel(gru)",
                "checkpoint_sha256": getattr(self, "ck_sha", None), "feature_version": tf.VERSION,
                "n_params": self.dm.get("n_params") if hasattr(self, "dm") else None,
                "classes": [self.label_payload(i) for i in range(len(self.labels))],
                "label_source": getattr(self, "label_meta", None),
                "calibration": self.calibration.public() if self.calibration else None,
                "sequence_limits": {k: v for k, v in getattr(self, "limits", {}).items() if k.startswith(("min_rows", "max_rows", "max_json"))},
                "device": "cpu", "landmark_device": "cpu (MediaPipe XNNPACK)", "ready": self.ready,
                "startup_checks": self.checks, "startup_errors": self.errors, "startup_ms": self.startup_ms,
                "supporting_pretrained_components": ["MediaPipe Pose Landmarker (full)", "MediaPipe Hand Landmarker"],
                "classifier_initialisation": "random (no pretrained classification weights)",
                "training_data": "BIM-SIGN Pose v1 subset p52-r1 (publisher MediaPipe Holistic landmarks)",
                "status_notice": NOTICE}

    def label_payload(self, i: int) -> dict:
        x = self.labels[i]
        return {k: x[k] for k in ("sign_id", "label_source", "label_ms", "label_en", "publisher_translation_confidence",
                                  "linguistic_review_status")} | {"mapping_source": self.label_meta["mapping_source"]}

    # ---------------------------------------------------------------- per-frame landmarks
    def landmarks_from_bytes(self, data: bytes, content_type: str | None, input_mirrored: bool = False) -> dict:
        from training.extract_landmarks import detect_full
        if not self.ready:
            return tp.unavailable(self.errors)
        t0 = time.perf_counter()
        rgb = decode_image(data, content_type, self.limits)
        if input_mirrored:
            rgb = np.ascontiguousarray(rgb[:, ::-1])
        t1 = time.perf_counter()
        with self.lock:                                 # MediaPipe landmarkers are not thread-safe
            det = detect_full(rgb)
        t2 = time.perf_counter()
        row = tf.from_detection(det)
        slots = {}
        if det["pose"] is not None:
            from training.landmark_features import assign_hands
            slots = {("person_left", "person_right")[s]: int(k) for s, k in assign_hands(det["pose"], det["hands"]).items()}
        del rgb
        return {"status": "ok", "row": row.astype(np.float32).tolist(), "row_format": "bim258 (pose 33x4, left 21x3, right 21x3; image-normalised)",
                "frame": {"pose_detected": det["pose"] is not None, "n_hands": len(det["hands"]), "hand_slots": slots,
                          "frame_hw": list(det["frame_hw"])},
                "input_mirrored_declared": bool(input_mirrored),
                "timing_ms": {"decode": round((t1 - t0) * 1000, 2), "landmarks": round((t2 - t1) * 1000, 2),
                              "total": round((time.perf_counter() - t0) * 1000, 2)}}

    def recognize_detections(self, body, top_k: int = 3) -> dict:
        """P5.4: {"frames": [detection, ...], "timestamps_ms": [...], "source": str} from browser MediaPipe.

        Each frame is converted by the same `from_detection` used for server-side frames, then follows
        the unchanged `recognize_rows` path (same quality gates, including the capture-gap rule)."""
        from ai.recognition import detection_input as di
        if not self.ready:
            return tp.unavailable(self.errors)
        if not isinstance(body, dict) or set(body) != {"frames", "timestamps_ms", "source"}:
            raise InputError("INVALID_SEQUENCE", "expected 'frames', 'timestamps_ms' and 'source'")
        source = di.parse_source(body["source"])
        frames = body["frames"]
        if not isinstance(frames, list) or not frames:
            raise InputError("INVALID_SEQUENCE", "frames must be a non-empty list")
        if len(frames) > self.limits["max_rows"]:
            raise InputError("SEQUENCE_TOO_LONG", f"at most {self.limits['max_rows']} frames", 413)
        rows = [tf.from_detection(di.parse_detection(f, self.limits, world=False)).tolist() for f in frames]
        res = self.recognize_rows(rows, body["timestamps_ms"], top_k)
        res["input"] = {"mode": "browser_landmarks", "landmark_source": source, "pixels_received": False}
        return res

    # ---------------------------------------------------------------- sequence recognition
    def parse_rows(self, rows, timestamps_ms=None) -> tuple[np.ndarray, np.ndarray | None]:
        lim = self.limits
        if not isinstance(rows, list) or not rows:
            raise InputError("INVALID_SEQUENCE", "rows must be a non-empty list", 422)
        if len(rows) > lim["max_rows"]:
            raise InputError("SEQUENCE_TOO_LONG", f"at most {lim['max_rows']} rows", 422)
        try:
            a = np.asarray(rows, dtype=np.float32)
        except (ValueError, TypeError):
            raise InputError("INVALID_SEQUENCE", "rows must be numeric", 422) from None
        if a.ndim != 2 or a.shape[1] != 258 or not np.isfinite(a).all():
            raise InputError("INVALID_SEQUENCE", "rows must be finite T x 258 numbers", 422)
        if np.abs(a).max(initial=0) > lim["max_abs_coordinate"]:
            raise InputError("INVALID_SEQUENCE", "coordinate outside the supported range", 422)
        ts = None
        if timestamps_ms is not None:
            try:
                ts = np.asarray(timestamps_ms, dtype=np.float64)
            except (ValueError, TypeError):
                raise InputError("INVALID_TIMESTAMPS", "timestamps_ms must be numeric", 422) from None
            if ts.shape != (len(a),) or not np.isfinite(ts).all() or (np.diff(ts) <= 0).any():
                raise InputError("INVALID_TIMESTAMPS", "one strictly increasing timestamp per row is required", 422)
        return a, ts

    def analyse_rows(self, a: np.ndarray, ts: np.ndarray | None):
        seq = tf.encode(a, timestamps=None)            # timestamps never reach the model
        stats = tp.sequence_stats(seq, ts)
        logits = emb = None
        if not seq.reasons:
            x, _, pad = tf.pad_batch([seq])
            with torch.no_grad():
                lg, e, rej = embed(self.model, torch.from_numpy(x), torch.from_numpy(pad))
            if not bool(rej[0]):
                logits, emb = lg[0].numpy(), e[0].numpy()
        return seq, stats, logits, emb

    def recognize_rows(self, rows, timestamps_ms=None, top_k: int = 3) -> dict:
        if not self.ready:
            return tp.unavailable(self.errors)
        t0 = time.perf_counter()
        a, ts = self.parse_rows(rows, timestamps_ms)
        seq, stats, logits, emb = self.analyse_rows(a, ts)
        reasons = list(seq.reasons) or ([] if logits is not None else ["NO_RETAINED_HAND"])
        t1 = time.perf_counter()
        res = tp.decide(reasons, stats, logits, emb, self.calibration, top_k=top_k)
        if res["prediction"]:
            res["prediction"] = {**self.label_payload(res["prediction"]["class_index"]), "score": res["prediction"]["score"]}
        res["candidates"] = [{**self.label_payload(c["class_index"]), "score": c["score"], "rank": c["rank"]}
                             for c in res["candidates"]]
        res["sequence"] = stats
        res["timestamps_used_by_model"] = False
        res["model"] = {"model_id": self.dm["model_id"], "checkpoint_sha256": self.ck_sha[:16],
                        "feature_version": tf.VERSION, "calibration_id": self.calibration.calibration_id}
        res["experimental_notice"] = NOTICE
        res["timing_ms"] = {"features_and_model": round((t1 - t0) * 1000, 2), "total": round((time.perf_counter() - t0) * 1000, 2)}
        return res
