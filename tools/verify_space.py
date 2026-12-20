"""Fail fast if a deployed tree does not pass both services' startup validation (used in the Space Docker build)."""
import sys

from ai.recognition.landmark_service import LandmarkRecognizer
from ai.recognition.temporal_service import TemporalRecognizer


def main() -> int:
    bad = 0
    for name, svc in (("static", LandmarkRecognizer()), ("dynamic", TemporalRecognizer())):
        print(name, "ready" if svc.ready else "FAILED", svc.errors)
        bad += not svc.ready
        if any("mediapipe" in e for e in svc.errors):   # build-log diagnostic only (services hide exception text)
            from training import preprocess_roi as pr
            try:
                pr._load()
            except Exception as exc:
                print("mediapipe load error:", type(exc).__name__, str(exc)[:500])
        svc.close()
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
