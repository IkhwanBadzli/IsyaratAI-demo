"""P5.0 metadata-only checks. No network, archive payloads or model evaluation."""

import csv
import hashlib
import io
import json
import zipfile
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

PRIVATE = Path(__file__).resolve().parents[1] / "datasets/private/p50"
PILOT = ("ambil", "baca", "berjalan", "berlari", "hujan", "makan", "minum", "terima_kasih")


def pinned(name, expected, limit=250000):
    with (PRIVATE / name).open("rb") as src:
        data = src.read(limit + 1)
    if hashlib.sha256(data).hexdigest() != expected:
        raise ValueError(f"Metadata hash mismatch: {name}")
    return data


def rows(data):
    return list(csv.DictReader(io.StringIO(data.decode("utf-8-sig"))))


def index(data):
    result = {r["canonical_id"]: r for r in data}
    if len(result) != len(data):
        raise ValueError("Duplicate canonical ID")
    return result


def compact_directory(compact, pilot, lengths, assignment):
    # Use only the central directory and end record. Do not open any ZIP members.
    cd = pinned("central.bin", "05d387a57d5032cb63ca48f90337f3513658ebc5cd44155f1779debf5e4351ed", 1634323)
    tail = pinned("tail.bin", "bf4e49cc4fade04aaf27f45829fe5fa90f9fd956ad94a039d7ee4426f40cf816")
    with zipfile.ZipFile(io.BytesIO(cd + tail[tail.rindex(b"PK\x05\x06"):])) as z:
        entries = [x for x in z.infolist() if not x.is_dir()]
    items = {Path(x.filename).stem: x for x in entries}
    if set(items) != compact or len(items) != len(entries):
        raise ValueError("Archive inventory differs from the manifest")
    # This hypothesis is supported by six sampled headers, not verified for all files.
    stride = 258 * 8
    if any((x.file_size - 128) % stride for x in entries):
        raise ValueError("Inconsistent assumed NPY layout")

    def summary(keys):
        estimated = {k: (items[k].file_size - 128) // stride for k in keys}
        values = list(estimated.values())
        groups = defaultdict(list)
        for k in keys:
            groups[items[k].CRC, items[k].file_size].append(assignment[k]["split"])
        return {
            "compressed_bytes": sum(items[k].compress_size for k in keys),
            "npy_bytes": sum(items[k].file_size for k in keys),
            "inferred_min_p05_median_p95_max": np.percentile(values, [0, 5, 50, 95, 100]).round(2).tolist(),
            "inferred_shorter_than_csv": sum(t < int(lengths[k]["num_frames"]) for k, t in estimated.items()),
            "inferred_under_10": sum(t < 10 for t in values),
            "inferred_over_128": sum(t > 128 for t in values),
            "crc_size_collision_groups": sum(len(v) > 1 for v in groups.values()),
            "cross_split_candidates": sum(len(set(v)) > 1 for v in groups.values()),
        }
    return {"all": summary(compact), "pilot": summary(pilot),
            "pilot_train": summary({k for k in pilot if assignment[k]["split"] == "train"})}


def assess():
    raw = pinned("21631884-metadata.zip", "61c81df3159d41619fb432b09f1e7adedeefc38bb06c6f0f5cf7a462d1a06551")
    with zipfile.ZipFile(io.BytesIO(raw)) as z:
        manifest = index(rows(z.read("metadata/manifest.csv")))
        lengths = index(rows(z.read("metadata/frame_counts.csv")))
        assignment = index(rows(z.read("metadata/splits/split_assignment.csv")))
        flags = index(rows(z.read("metadata/review_candidates.csv")))
        vocab = rows(z.read("metadata/gloss_vocabulary.csv"))
    if not manifest.keys() == lengths.keys() == assignment.keys() or not flags.keys() <= manifest.keys():
        raise ValueError("Inconsistent sample sets")
    labels = {x["gloss_id"]: x["gloss_malay"] for x in vocab}
    for source in (manifest, lengths, assignment):
        for key, row in source.items():
            if row["gloss"] != labels[row["gloss_id"]] or row["gloss"] != manifest[key]["gloss"]:
                raise ValueError("Label mismatch")

    def counts(keys):
        return dict(sorted(Counter(assignment[k]["split"] for k in keys).items()))

    def frames(keys):
        values = [int(lengths[k]["num_frames"]) for k in keys]
        return dict(n=len(values), min_p05_median_p95_max=np.percentile(values, [0, 5, 50, 95, 100]).round(2).tolist(),
                    mean=round(float(np.mean(values)), 2), total=sum(values))

    compact = {k for k, row in manifest.items() if row["has_keypoints_258"] == "1"}
    pilot = {k for k in compact - flags.keys() if manifest[k]["gloss"] in PILOT}
    signers = defaultdict(set)
    mysign = rows(pinned("MySign-metadata.csv", "6759a8b70636eefd03d086f9137601c1a5074b3b4c02f7a3b3da68f6c86a837d"))
    for row in mysign:
        signers[row["signer_id"]].add(row["gloss"])
    return {
        "manifest": counts(manifest), "vocabulary": len(labels),
        "availability": {field: sum(r[field] == "1" for r in manifest.values())
                         for field in ("has_keypoints_258", "has_normalized", "has_landmarks_full")},
        "compact": counts(compact), "compact_lengths": frames(compact),
        "review_flags": len(flags), "compact_flagged": len(compact & flags.keys()),
        "pilot": counts(pilot), "pilot_by_gloss": {
            g: counts(k for k in pilot if manifest[k]["gloss"] == g) for g in PILOT},
        "pilot_train_lengths": frames(k for k in pilot if assignment[k]["split"] == "train"),
        "directory_estimates": compact_directory(compact, pilot, lengths, assignment),
        "mysign": {"rows": len(mysign), "files": len({r["file_name"] for r in mysign}),
                   "signers": len(signers), "shared_glosses": len(set.intersection(*signers.values()))},
    }


if __name__ == "__main__":
    print(json.dumps(assess(), indent=2))
