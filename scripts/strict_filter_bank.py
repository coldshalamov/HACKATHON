#!/usr/bin/env python3
"""
Strict QC of doctor_bank using MediaPipe face pose (yaw/pitch).

KEEP only:
  - true FRONT: |yaw| small, |pitch| small
  - true SIDE (L/R profile): |yaw| large, |pitch| small

REJECT:
  - 3/4 oblique (medium yaw)
  - worm's-eye / from-below (large pitch)
  - no face / unusable
  - before/after angle mismatch
"""

from __future__ import annotations

import json
import shutil
from pathlib import Path

import numpy as np
from PIL import Image, ImageChops, ImageOps, ImageStat

ROOT = Path(__file__).resolve().parents[1]
BANK = ROOT / "doctor_bank"
REJECTED = ROOT / "doctor_bank_rejected"
MODEL = ROOT / "models" / "face_landmarker.task"

# Pose thresholds (from MediaPipe facial_transformation_matrix)
YAW_FRONT_MAX = 0.22
YAW_SIDE_MIN = 0.78
PITCH_MAX = 0.26  # reject worm's-eye / looking-up-from-below
# 3/4 lives between front and side yaw


def _make_landmarker():
    from mediapipe.tasks import python
    from mediapipe.tasks.python import vision

    base = python.BaseOptions(model_asset_path=str(MODEL))
    opts = vision.FaceLandmarkerOptions(
        base_options=base,
        output_face_blendshapes=False,
        output_facial_transformation_matrixes=True,
        num_faces=1,
    )
    return vision.FaceLandmarker.create_from_options(opts)


LANDMARKER = None


def get_landmarker():
    global LANDMARKER
    if LANDMARKER is None:
        if not MODEL.exists():
            raise FileNotFoundError(f"Missing model: {MODEL}")
        LANDMARKER = _make_landmarker()
    return LANDMARKER


def pose_from_mediapipe(im: Image.Image) -> dict | None:
    """Return yaw/pitch magnitudes from facial transform, or None if no face."""
    from mediapipe import Image as MPImage
    from mediapipe import ImageFormat

    arr = np.asarray(im.convert("RGB"))
    mp_image = MPImage(image_format=ImageFormat.SRGB, data=arr)
    result = get_landmarker().detect(mp_image)
    if not result.face_landmarks:
        return None
    if not result.facial_transformation_matrixes:
        return None
    M = np.array(result.facial_transformation_matrixes[0], dtype=float).reshape(4, 4)
    yaw = abs(float(M[0, 2]))
    pitch = abs(float(M[1, 2]))
    # also eye distance as quality signal
    lm = result.face_landmarks[0]
    iod = abs(lm[263].x - lm[33].x)
    return {"yaw": yaw, "pitch": pitch, "iod": iod, "M": M}


def classify_mp(im: Image.Image) -> tuple[str, dict]:
    """MediaPipe-only class: front | side | reject. No soft fallbacks."""
    pose = pose_from_mediapipe(im)
    if pose is None:
        return "reject", {"reason": "no_face"}
    yaw, pitch = pose["yaw"], pose["pitch"]
    debug = {"yaw": round(yaw, 3), "pitch": round(pitch, 3), "iod": round(pose.get("iod", 0), 3)}
    if pitch > PITCH_MAX:
        return "reject", {**debug, "reason": "pitch_worms_eye"}
    if yaw <= YAW_FRONT_MAX:
        return "front", {**debug, "reason": "front"}
    if yaw >= YAW_SIDE_MIN:
        return "side", {**debug, "reason": "side"}
    return "reject", {**debug, "reason": "oblique_or_weird_yaw"}


def pair_ok(
    before: Image.Image,
    after: Image.Image,
    meta: dict | None = None,
    doctor_slug: str = "",
) -> tuple[bool, str, dict, dict]:
    """Both images must be MediaPipe-confirmed same class (front or side)."""
    ab, db = classify_mp(before)
    aa, da = classify_mp(after)
    if ab == "reject" or aa == "reject":
        return False, "reject", db, da
    if ab != aa:
        return False, "mismatch", db, da
    r1 = before.size[0] / max(1, before.size[1])
    r2 = after.size[0] / max(1, after.size[1])
    if abs(r1 - r2) / max(r1, r2) > 0.28:
        return False, "aspect", db, da
    return True, ab, db, da


def main() -> None:
    if not MODEL.exists():
        raise SystemExit(f"Download face landmarker model to {MODEL}")

    if REJECTED.exists():
        shutil.rmtree(REJECTED)
    REJECTED.mkdir(parents=True, exist_ok=True)

    # warm up landmarker once
    get_landmarker()

    stats = {"scanned": 0, "kept": 0, "rejected": 0, "reasons": {}}
    kept_by_doc: dict[str, dict] = {}

    for doc_dir in sorted(BANK.iterdir()):
        if not doc_dir.is_dir() or not (doc_dir / "doctor.json").exists():
            continue
        doctor = json.loads((doc_dir / "doctor.json").read_text(encoding="utf-8"))
        kept = []
        for angle_folder in ("front", "side"):
            adir = doc_dir / angle_folder
            if not adir.exists():
                continue
            for case in sorted(adir.iterdir()):
                if not case.is_dir():
                    continue
                bp, ap = case / "before.jpg", case / "after.jpg"
                if not (bp.exists() and ap.exists()):
                    continue
                stats["scanned"] += 1
                before = Image.open(bp).convert("RGB")
                after = Image.open(ap).convert("RGB")
                meta = {}
                if (case / "meta.json").exists():
                    meta = json.loads((case / "meta.json").read_text(encoding="utf-8"))
                ok, label, db, da = pair_ok(
                    before, after, meta=meta, doctor_slug=doc_dir.name
                )
                if not ok:
                    stats["rejected"] += 1
                    reason = f"{db.get('reason','?')}|{da.get('reason','?')}|{label}"
                    stats["reasons"][reason] = stats["reasons"].get(reason, 0) + 1
                    dest = REJECTED / doc_dir.name / f"{angle_folder}_{case.name}"
                    dest.mkdir(parents=True, exist_ok=True)
                    before.save(dest / "before.jpg", quality=88)
                    after.save(dest / "after.jpg", quality=88)
                    (dest / "why.json").write_text(
                        json.dumps({"before": db, "after": da, "label": label}, indent=2),
                        encoding="utf-8",
                    )
                    continue
                kept.append(
                    {
                        "angle": label,
                        "before": before,
                        "after": after,
                        "meta": meta,
                        "pose_before": db,
                        "pose_after": da,
                    }
                )
                stats["kept"] += 1
        kept_by_doc[doc_dir.name] = {"doctor": doctor, "pairs": kept}
        print(
            f"{doc_dir.name}: kept {len(kept)} "
            f"(front={sum(1 for p in kept if p['angle']=='front')} "
            f"side={sum(1 for p in kept if p['angle']=='side')}) "
            f"from scanned folders"
        )

    # rewrite bank
    for slug, bundle in kept_by_doc.items():
        doc_dir = BANK / slug
        for sub in ("front", "side"):
            p = doc_dir / sub
            if p.exists():
                shutil.rmtree(p)
            p.mkdir(parents=True, exist_ok=True)
        counters = {"front": 0, "side": 0}
        catalog = []
        for p in bundle["pairs"]:
            counters[p["angle"]] += 1
            n = counters[p["angle"]]
            case_dir = doc_dir / p["angle"] / f"case_{n:03d}"
            case_dir.mkdir(parents=True, exist_ok=True)
            p["before"].save(case_dir / "before.jpg", "JPEG", quality=92, optimize=True)
            p["after"].save(case_dir / "after.jpg", "JPEG", quality=92, optimize=True)
            entry = {
                **{k: v for k, v in p["meta"].items() if k not in ("before", "after", "angle", "case_id")},
                "case_id": f"case_{n:03d}",
                "angle": p["angle"],
                "before": f"{slug}/{p['angle']}/case_{n:03d}/before.jpg",
                "after": f"{slug}/{p['angle']}/case_{n:03d}/after.jpg",
                "pose_before": p["pose_before"],
                "pose_after": p["pose_after"],
                "qc": "mediapipe_yaw_pitch_v1",
            }
            (case_dir / "meta.json").write_text(json.dumps(entry, indent=2), encoding="utf-8")
            catalog.append(entry)
        doctor = bundle["doctor"]
        doctor["front_cases"] = counters["front"]
        doctor["side_cases"] = counters["side"]
        doctor["total_cases"] = counters["front"] + counters["side"]
        doctor["quality_rules"] = [
            "MediaPipe face pose: true front or true L/R profile only",
            "Rejects 3/4 oblique (medium yaw) and worm's-eye (high pitch)",
            "Before and after must share the same angle class",
        ]
        (doc_dir / "doctor.json").write_text(json.dumps(doctor, indent=2), encoding="utf-8")
        (doc_dir / "catalog.json").write_text(json.dumps(catalog, indent=2), encoding="utf-8")

    summary = {"doctors": [], "total_pairs": 0, "qc": stats}
    for doc_dir in sorted(BANK.iterdir()):
        dj = doc_dir / "doctor.json"
        if dj.exists():
            d = json.loads(dj.read_text(encoding="utf-8"))
            summary["doctors"].append(d)
            summary["total_pairs"] += d.get("total_cases", 0)
    (BANK / "SUMMARY.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    lines = [
        "# Doctor Rhinoplasty Bank — strict pose QC",
        "",
        "Only **true front** or **true left/right profile** pairs (MediaPipe yaw/pitch).",
        "",
        f"- Scanned: **{stats['scanned']}**",
        f"- Kept: **{stats['kept']}**",
        f"- Rejected: **{stats['rejected']}** (see `doctor_bank_rejected/`)",
        "",
        "| Doctor | Front | Side | Total |",
        "|--------|------:|-----:|------:|",
    ]
    for d in summary["doctors"]:
        lines.append(
            f"| {d['name']} | {d['front_cases']} | {d['side_cases']} | {d['total_cases']} |"
        )
    lines += ["", f"**Total pairs:** {summary['total_pairs']}", ""]
    (BANK / "README.md").write_text("\n".join(lines), encoding="utf-8")
    print("\n".join(lines))
    print("reject reasons top:", sorted(stats["reasons"].items(), key=lambda x: -x[1])[:15])


if __name__ == "__main__":
    main()
