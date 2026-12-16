"""License-plate pipeline entry point.

Runs the implemented phases for every image of each dataset split and saves
the artifacts under ``data/preprocessed``. Phase 3 (segmentation) and Phase 4
(recognition/training/evaluation) are connected when available.

Run without arguments from ``src/features``::

    cd src/features
    python main.py

Outputs, per split:
    <split>_images/annotated/<base>.png
    <split>_images/plates/<base>_plate<k>.png
    <split>_images/debug_segmentation/*
    <split>_images/debug_recognition/*
    <split>_annotations/detections.csv
    <split>_annotations/predictions.csv
    metrics.json
    model/char_model.joblib (or reused when config hash matches)
"""

from __future__ import annotations

import csv
import hashlib
import importlib
import json
import random
import sys
from collections import Counter
from collections.abc import Callable
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

try:
    import cv2
except ImportError as exc:
    raise RuntimeError(
        "OpenCV (cv2) is required to run the pipeline. "
        "Install it with 'pip install opencv-python'."
    ) from exc

import numpy as np

from src.features.detection import detect_license_plate, draw_plate_bbox
from src.features.preprocessing import preprocess_image
from src.features.recognition import (
    build_feature_vector,
    feature_vector_size,
    load_model,
    predict_character,
    recognize_plate_characters,
    reconstruct_plate_text,
    save_model,
    train_character_classifier,
)

DATA_DIR = REPO_ROOT / "data"
SPLITS_DIR = DATA_DIR / "splits"
RAW_IMAGES_DIR = (DATA_DIR / "raw" / "cars" / "images").resolve()
PREPROCESSED_ROOT = DATA_DIR / "preprocessed"

SPLITS = ("train", "validation", "test")
INPUT_EXTENSION = ".png"
OUTPUT_EXTENSION = ".png"
ANNOTATED_SUBDIR = "annotated"
PLATES_SUBDIR = "plates"
RESULTS_FILENAME = "detections.csv"
PREDICTIONS_FILENAME = "predictions.csv"
METRICS_FILENAME = "metrics.json"
MODEL_DIRNAME = "model"
MODEL_FILENAME = "char_model.joblib"

# Phase 1: preprocessing.
USE_CLAHE = True
USE_BILATERAL = True
CLAHE_CLIP_LIMIT = 2.0
CLAHE_TILE_GRID_SIZE = (8, 8)
BILATERAL_D = 9
BILATERAL_SIGMA_COLOR = 75.0
BILATERAL_SIGMA_SPACE = 75.0

# Phase 2: detection.
BINARIZE_METHOD = "otsu"
BLOCK_SIZE = 11
ADAPTIVE_C = 2.0
MIN_CONTOUR_AREA = 500.0
CANNY_THRESHOLD1 = 100.0
CANNY_THRESHOLD2 = 200.0
MIN_PLATE_AREA = 500.0
PLATE_ASPECT_RATIO = (1.2, 6.8)
MIN_RECTANGULARITY = 0.25
MIN_DETECTION_SCORE = 0.58
PLATE_PADDING = 0
APPLY_PERSPECTIVE = True
REAPPLY_PREPROCESSING = False
DETECTION_PARAMS = {
    "min_plate_area": MIN_PLATE_AREA,
    "aspect_ratio_range": PLATE_ASPECT_RATIO,
    "min_rectangularity": MIN_RECTANGULARITY,
    "min_score": MIN_DETECTION_SCORE,
    "plate_padding": PLATE_PADDING,
    "apply_perspective": APPLY_PERSPECTIVE,
}

# Phase 4: feature/model config (deterministic). HOG/LBP require skimage;
# if unavailable we use deterministic numpy fallbacks (never silent geometric-only).
RANDOM_STATE = 42
FORMAT_PRIOR_MIN_RATIO = 0.95
FORMAT_TOKEN_DIGIT = "D"
FORMAT_TOKEN_LETTER = "L"
MIN_CONFIDENCE = 0.0
UNKNOWN_CHAR = "?"

# Single source of truth for segmentation params (used by phase 3 and recognition path).
# Keep defaults from segmentation.py (single source) except explicit, safe overrides.
# border_margin_ratio is a float ratio resolved per-image inside segment_characters.
SEGMENTATION_PARAMS = {
    "border_margin_ratio": 0.03,
}

RESULT_FIELDS = (
    "image",
    "source",
    "split",
    "found",
    "bbox_x",
    "bbox_y",
    "bbox_w",
    "bbox_h",
    "score",
    "candidate_count",
    "plate_path",
    "text",
)


def _load_optional_phase(
    module_name: str,
    attribute: str,
) -> Callable[..., object] | None:
    """Return an optional phase orchestrator, or ``None`` when absent."""
    try:
        module = importlib.import_module(module_name)
    except ModuleNotFoundError as exc:
        if exc.name == module_name:
            return None
        raise
    orchestrator = getattr(module, attribute, None)
    if orchestrator is None or not callable(orchestrator):
        return None
    return orchestrator


SEGMENT_CHARACTERS = _load_optional_phase(
    "src.features.segmentation", "segment_characters"
)

def _resolve_repo_path(raw_path: str) -> Path:
    """Resolve a CSV path relative to the repository root."""
    path = Path(raw_path)
    if not path.is_absolute():
        path = REPO_ROOT / path
    return path.resolve()


def _split_images_csv(split: str) -> Path:
    """Return the split image CSV path, supporting repo naming variants."""
    candidates = (
        SPLITS_DIR / f"{split}_images.csv",
        SPLITS_DIR / f"{split}_images_cars.csv",
    )
    for path in candidates:
        if path.is_file():
            return path
    tried = ", ".join(str(path) for path in candidates)
    raise FileNotFoundError(
        f"Split CSV not found for split '{split}'. Tried: {tried}"
    )


def _read_source_paths(csv_path: Path) -> list[tuple[str, Path]]:
    """Read unique ``(raw_path, resolved_path)`` pairs from a split CSV."""
    if not csv_path.is_file():
        raise FileNotFoundError(f"Split CSV not found: {csv_path}")

    pairs: list[tuple[str, Path]] = []
    seen: set[Path] = set()
    with csv_path.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        fieldnames = reader.fieldnames or []
        if "image_path" not in fieldnames:
            raise ValueError(
                f"CSV {csv_path} has no 'image_path' column: {fieldnames}"
            )
        for row in reader:
            raw_path = (row.get("image_path") or "").strip()
            if not raw_path:
                continue
            resolved = _resolve_repo_path(raw_path)
            if resolved in seen:
                continue
            seen.add(resolved)
            pairs.append((raw_path, resolved))
    return pairs


def _preprocessed_input(split: str, source_path: Path) -> Path:
    """Map a raw dataset image to its preprocessed input path."""
    try:
        relative = source_path.relative_to(RAW_IMAGES_DIR)
    except ValueError as exc:
        raise ValueError(
            f"Image path is outside {RAW_IMAGES_DIR}: {source_path}"
        ) from exc
    return (
        PREPROCESSED_ROOT
        / f"{split}_images"
        / relative.with_suffix(INPUT_EXTENSION)
    )


def _empty_stats() -> dict[str, int]:
    return {
        "images": 0,
        "processed": 0,
        "plates": 0,
        "chars": 0,
        "texts": 0,
        "missing": 0,
        "failed": 0,
    }


def _unique_stem(base: str, used: set[str]) -> str:
    stem = base
    suffix = 2
    while stem in used:
        stem = f"{base}_{suffix}"
        suffix += 1
    used.add(stem)
    return stem


def _imread(path: Path) -> np.ndarray | None:
    try:
        data = np.fromfile(str(path), dtype=np.uint8)
    except OSError:
        return None
    if data.size == 0:
        return None
    return cv2.imdecode(data, cv2.IMREAD_COLOR)


def _imwrite(path: Path, image: np.ndarray) -> bool:
    success, buffer = cv2.imencode(OUTPUT_EXTENSION, image)
    if not success:
        return False
    try:
        buffer.tofile(str(path))
    except OSError:
        return False
    return True


def _draw_char_boxes(image: np.ndarray, characters: list[dict[str, object]]) -> np.ndarray:
    canvas = image.copy() if image.ndim == 3 else cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
    for item in characters:
        bbox = item.get("bbox")
        if not bbox or len(bbox) != 4:
            continue
        x, y, w, h = (int(v) for v in bbox)
        cv2.rectangle(canvas, (x, y), (x + w, y + h), (0, 255, 0), 1)
    return canvas


def _safe_text(value: object) -> str:
    if value is None:
        return ""
    return str(value)

# ---------------------------------------------------------------------------
# Ground truth loading (from existing LPS split annotations)
# ---------------------------------------------------------------------------

def _cars_annotations_csv(split: str) -> Path:
    path = SPLITS_DIR / f"{split}_annotations_cars.csv"
    if not path.is_file():
        raise FileNotFoundError(f"Missing cars annotation CSV for detection eval: {path}")
    return path


def _load_car_gt_bboxes(split: str) -> dict[str, tuple[int, int, int, int]]:
    """Load GT car/plate bbox per image stem (x,y,w,h in pixels)."""
    csv_path = _cars_annotations_csv(split)
    out: dict[str, tuple[int, int, int, int]] = {}
    with csv_path.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        required = {"image_path", "x_center", "y_center", "width", "height"}
        missing = required - set(reader.fieldnames or [])
        if missing:
            raise ValueError(f"Cars annotation CSV {csv_path} missing columns: {sorted(missing)}")
        for row in reader:
            stem = Path((row.get("image_path") or "").strip()).stem
            if not stem:
                continue
            try:
                xc = float(row["x_center"]); yc = float(row["y_center"])
                w = float(row["width"]); h = float(row["height"])
                # These are normalized YOLO coords in this dataset; convert using image size if available, else keep normalized bbox
                # but easier: store normalized and compare with normalized pred bbox.
                out[stem] = (xc, yc, w, h)
            except Exception:
                continue
    return out


def _bbox_iou_xywh(a: tuple[float, float, float, float], b: tuple[float, float, float, float]) -> float:
    ax, ay, aw, ah = a
    bx, by, bw, bh = b
    ax2, ay2 = ax + aw, ay + ah
    bx2, by2 = bx + bw, by + bh
    inter_w = max(0.0, min(ax2, bx2) - max(ax, bx))
    inter_h = max(0.0, min(ay2, by2) - max(ay, by))
    inter = inter_w * inter_h
    union = max(0.0, aw * ah) + max(0.0, bw * bh) - inter
    return float(inter / union) if union > 0 else 0.0


def _load_plate_gt_bboxes_pixels(split: str) -> dict[str, tuple[float, float, float, float]]:
    """Load an approximate plate GT bbox (pixel xywh) from LPS char annotations.

    This is a diagnostic proxy: union of GT character boxes per image. It uses
    existing split metadata (LPS annotations + cars image_path for size) and does
    not invent labels. Returns empty dict when unavailable.
    """
    lps_csv = _split_lps_annotations_csv(split)
    cars_csv = _cars_annotations_csv(split)
    # map stem -> image path/size
    size_map: dict[str, tuple[int, int, Path]] = {}
    with cars_csv.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        for row in reader:
            stem = Path((row.get("image_path") or "").strip()).stem
            if not stem or stem in size_map:
                continue
            raw_ref = (row.get("image_path") or "").strip()
            img_path = None
            if raw_ref:
                p = Path(raw_ref)
                clean = raw_ref.lstrip("./")
                for c in [p, (REPO_ROOT / p), (REPO_ROOT / clean), (DATA_DIR / p.name)]:
                    if c.is_file():
                        img_path = c
                        break
            if img_path is None:
                for ext in (".png", ".jpg", ".jpeg"):
                    p = PREPROCESSED_ROOT / f"{split}_images" / f"{stem}{ext}"
                    if p.is_file():
                        img_path = p
                        break
            if img_path is None:
                continue
            img = _imread(img_path)
            if img is None:
                continue
            ih, iw = img.shape[:2]
            size_map[stem] = (iw, ih, img_path)
    grouped: dict[str, list[tuple[float, float, float, float]]] = {}
    with lps_csv.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        for row in reader:
            stem = Path((row.get("image_path") or "").strip()).stem
            if not stem or stem not in size_map:
                continue
            try:
                xc = float(row["x_center"]); yc = float(row["y_center"])
                bw = float(row["width"]); bh = float(row["height"])
            except Exception:
                continue
            iw, ih, _ = size_map[stem]
            x = (xc - bw / 2.0) * iw
            y = (yc - bh / 2.0) * ih
            w = bw * iw
            h = bh * ih
            grouped.setdefault(stem, []).append((x, y, w, h))
    out: dict[str, tuple[float, float, float, float]] = {}
    for stem, boxes in grouped.items():
        xs = [b[0] for b in boxes]
        ys = [b[1] for b in boxes]
        x2s = [b[0] + b[2] for b in boxes]
        y2s = [b[1] + b[3] for b in boxes]
        x0, y0, x1, y1 = min(xs), min(ys), max(x2s), max(y2s)
        # small margin to approximate full plate from char union
        iw, ih, _ = size_map[stem]
        mx = 0.15 * (x1 - x0)
        my = 0.35 * (y1 - y0)
        x0 = max(0.0, x0 - mx); y0 = max(0.0, y0 - my)
        x1 = min(float(iw), x1 + mx); y1 = min(float(ih), y1 + my)
        out[stem] = (x0, y0, max(1.0, x1 - x0), max(1.0, y1 - y0))
    return out


def _lp_class_names() -> list[str]:
    path = DATA_DIR / "raw" / "lps" / "classes.txt"
    if not path.is_file():
        raise FileNotFoundError(
            "Missing class names file required to decode plate text labels: "
            f"{path}. This file is needed to map class_id -> character."
        )
    names = [line.strip() for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    if not names:
        raise ValueError(f"Class names file is empty: {path}")
    return names


def _split_lps_annotations_csv(split: str) -> Path:
    path = SPLITS_DIR / f"{split}_annotations_lps.csv"
    if not path.is_file():
        raise FileNotFoundError(
            "Missing LPS annotation CSV required for Phase 4 ground-truth labels: "
            f"{path}. Expected split annotation metadata with class_id and object_id."
        )
    return path


def _load_split_ground_truth(split: str) -> dict[str, str]:
    """Load GT plate text per image stem for a split.

    Uses existing split metadata: ``data/splits/<split>_annotations_lps.csv`` and
    ``data/raw/lps/classes.txt``. Characters are ordered by object_id then x_center.

    Returns:
        dict mapping image stem -> GT text.

    Raises:
        FileNotFoundError/ValueError with clear message when labels are unavailable.
    """
    csv_path = _split_lps_annotations_csv(split)
    class_names = _lp_class_names()
    grouped: dict[str, list[dict[str, str]]] = {}
    with csv_path.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        required = {"image_path", "object_id", "class_id"}
        missing = required - set(reader.fieldnames or [])
        if missing:
            raise ValueError(
                f"Annotation CSV {csv_path} missing required columns: {sorted(missing)}"
            )
        for row in reader:
            stem = Path((row.get("image_path") or "").strip()).stem
            if not stem:
                continue
            grouped.setdefault(stem, []).append(row)

    if not grouped:
        raise ValueError(
            f"No ground-truth annotations found in {csv_path}. Cannot train/evaluate Phase 4."
        )

    gt: dict[str, str] = {}
    for stem, rows in grouped.items():
        # Order GT by visual reading order. Use y_center row-clustering then x_center.
        # object_id is not trusted as reading order (audit showed mismatches with x on 2-line plates).
        enriched = []
        for r in rows:
            try:
                xc = float(r.get("x_center") or 0.0)
            except Exception:
                xc = 0.0
            try:
                yc = float(r.get("y_center") or 0.0)
            except Exception:
                yc = 0.0
            try:
                oid = int(float(r.get("object_id") or 0))
            except Exception:
                oid = 0
            enriched.append((yc, xc, oid, r))
        ys = [e[0] for e in enriched]
        if ys and (max(ys) - min(ys) > 0.25) and len(enriched) > 1:
            # two-line plate: split by median y
            y_sorted = sorted(ys)
            mid = y_sorted[len(y_sorted)//2]
            top = [e for e in enriched if e[0] <= mid]
            bot = [e for e in enriched if e[0] > mid]
            # if split is degenerate, fall back to simple x sort
            if not top or not bot:
                rows_sorted = [e[3] for e in sorted(enriched, key=lambda z:(z[0], z[1], z[2]))]
            else:
                top = [e[3] for e in sorted(top, key=lambda z:(z[1], z[2]))]
                bot = [e[3] for e in sorted(bot, key=lambda z:(z[1], z[2]))]
                rows_sorted = top + bot
        else:
            rows_sorted = [e[3] for e in sorted(enriched, key=lambda z:(z[1], z[2]))]
        chars: list[str] = []
        for r in rows_sorted:
            try:
                cid = int(float(r.get("class_id") or -1))
            except Exception as exc:
                raise ValueError(f"Invalid class_id in {csv_path} for stem {stem}: {r!r}") from exc
            if cid < 0 or cid >= len(class_names):
                raise ValueError(
                    f"class_id {cid} out of range for classes.txt (n={len(class_names)}) in {csv_path}, stem {stem}"
                )
            chars.append(class_names[cid])
        gt[stem] = "".join(chars)
    return gt


def _format_pattern(text: str) -> str:
    out = []
    for ch in str(text):
        if ch.isdigit():
            out.append(FORMAT_TOKEN_DIGIT)
        elif ch.isalpha():
            out.append(FORMAT_TOKEN_LETTER)
        else:
            out.append("?")
    return "".join(out)


def _infer_plate_format(train_gt: dict[str, str]) -> str | None:
    """Infer a fixed plate format from TRAIN labels only.

    Returns format string like 'LLDDDLL' or None when no dominant fixed format.
    """
    if not train_gt:
        return None
    patterns = Counter(_format_pattern(t) for t in train_gt.values() if t)
    if not patterns:
        return None
    pattern, count = patterns.most_common(1)[0]
    ratio = count / max(1, sum(patterns.values()))
    # Avoid using unknown-token formats.
    if "?" in pattern:
        return None
    if ratio >= FORMAT_PRIOR_MIN_RATIO:
        return pattern
    return None

# ---------------------------------------------------------------------------
# Phase 4 dataset / training / evaluation
# ---------------------------------------------------------------------------

def _available_feature_types() -> tuple[tuple[str, ...], str]:
    """Pick usable feature types for this environment.

    Prefers HOG+LBP+geometric. HOG/LBP have deterministic numpy fallbacks when
    skimage is missing (no silent degradation to geometric-only).
    """
    try:
        import skimage.feature  # noqa: F401
        backend = "skimage"
    except Exception as exc:
        backend = f"numpy_fallback({exc.__class__.__name__})"
        print(f"[phase4][WARN] skimage unavailable ({exc.__class__.__name__}); using deterministic HOG/LBP numpy fallbacks (NOT geometric-only).")
    return ("hog", "lbp", "geometric"), backend


def _feature_config(feature_types: tuple[str, ...]) -> dict[str, object]:
    # Shared normalization config used by feature builders (documented in recognition.py).
    cfg: dict[str, object] = {
        "normalize": {"size": (32, 64), "padding": 2, "keep_aspect_ratio": True, "polarity": "auto", "binarize": False},
    }
    if "hog" in feature_types:
        cfg["hog"] = {
            "resize_to": (32, 64),
            "orientations": 9,
            "pixels_per_cell": (8, 8),
            "cells_per_block": (2, 2),
            "block_norm": "L2-Hys",
        }
    if "lbp" in feature_types:
        cfg["lbp"] = {
            "resize_to": (32, 64),
            "num_points": 24,
            "radius": 3,
            "method": "uniform",
            "multiscale": ((8, 1), (16, 2), (24, 3)),
        }
    if "geometric" in feature_types:
        cfg["geometric"] = {}
    return cfg


def _config_hash(payload: dict[str, object]) -> str:
    raw = json.dumps(payload, sort_keys=True, ensure_ascii=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()[:16]


def _collect_train_character_dataset(
    train_rows: list[dict[str, object]],
    train_gt: dict[str, str],
    feature_types: tuple[str, ...],
    feature_config: dict[str, object],
) -> tuple[np.ndarray, np.ndarray, dict[str, object]]:
    """Build character training matrix from TRAIN split only.

    Uses segmentation crops already computed for train images and pairs them with
    GT only when number of crops == number of GT chars. Never does blind zip.
    """
    X_list: list[np.ndarray] = []
    y_list: list[str] = []
    stats = {
        "train_images_total": len(train_rows),
        "train_gt_available": 0,
        "used_plates": 0,
        "discarded_plates": 0,
        "discard_reasons": {},
        "used_char_samples": 0,
    }
    reasons: Counter[str] = Counter()

    for row in train_rows:
        stem = Path(str(row.get("image", ""))).stem
        gt = train_gt.get(stem)
        if not gt:
            reasons["missing_gt"] += 1
            continue
        stats["train_gt_available"] += 1
        chars = row.get("characters") or []
        if not isinstance(chars, list) or len(chars) == 0:
            reasons["no_segmented_chars"] += 1
            continue
        if len(chars) != len(gt):
            reasons[f"length_mismatch_seg{len(chars)}_gt{len(gt)}"] += 1
            continue
        # Safe 1:1 pairing by order only when lengths match exactly.
        local_vecs: list[np.ndarray] = []
        local_labels: list[str] = []
        ok = True
        for item, label in zip(chars, gt):
            if not isinstance(item, dict) or "crop" not in item:
                ok = False
                break
            crop = item.get("crop")
            if not isinstance(crop, np.ndarray):
                ok = False
                break
            try:
                vec = build_feature_vector(crop, feature_types=feature_types, feature_config=feature_config)
            except Exception:
                ok = False
                break
            local_vecs.append(np.asarray(vec, dtype=np.float32).reshape(-1))
            local_labels.append(str(label))
        if not ok or not local_vecs:
            reasons["feature_extraction_failed"] += 1
            continue
        X_list.extend(local_vecs)
        y_list.extend(local_labels)
        stats["used_plates"] += 1
        stats["used_char_samples"] += len(local_labels)

    stats["discarded_plates"] = int(stats["train_gt_available"] - stats["used_plates"])
    # Keep reason histogram compact.
    stats["discard_reasons"] = dict(reasons.most_common(15))

    if not X_list:
        raise ValueError(
            "No training character samples could be built from TRAIN split. "
            "Causes: missing GT, segmentation/GT length mismatches, or feature extraction failures. "
            f"Stats: {stats}"
        )

    X = np.stack(X_list).astype(np.float32)
    y = np.asarray(y_list, dtype=object)
    return X, y, stats

def _evaluate_rows(
    rows: list[dict[str, object]],
    gt_map: dict[str, str],
    *,
    min_confidence: float,
    unknown_char: str,
    plate_format: str | None,
) -> dict[str, object]:
    """Compute metrics for a split.

    Plate exact-match is over ALL images in split rows (detection/segmentation
    failure => predicted text "" so it counts as failure).
    Char accuracy is computed only on aligned plates (same length and both non-empty).
    """
    total_images = len(rows)
    exact = 0
    aligned_plates = 0
    total_chars = 0
    correct_chars = 0
    covered_with_gt = 0
    pred_nonempty = 0
    confusion: Counter[str] = Counter()

    for row in rows:
        stem = Path(str(row.get("image", ""))).stem
        gt = gt_map.get(stem, "")
        pred = str(row.get("pred_text", ""))
        if pred:
            pred_nonempty += 1
        if stem in gt_map:
            covered_with_gt += 1
        if pred == gt:
            exact += 1
        # alignment for char metrics
        if gt and pred and len(gt) == len(pred):
            aligned_plates += 1
            for g, p in zip(gt, pred):
                total_chars += 1
                if g == p:
                    correct_chars += 1
                else:
                    confusion[f"{g}->{p}"] += 1

    char_acc = (correct_chars / total_chars) if total_chars else 0.0
    plate_acc = (exact / total_images) if total_images else 0.0
    alignment_coverage = (aligned_plates / covered_with_gt) if covered_with_gt else 0.0
    return {
        "images": total_images,
        "images_with_gt": covered_with_gt,
        "plate_exact_match": exact,
        "plate_accuracy": plate_acc,
        "char_correct": correct_chars,
        "char_total": total_chars,
        "char_accuracy": char_acc,
        "aligned_plates": aligned_plates,
        "alignment_coverage": alignment_coverage,
        "pred_nonempty": pred_nonempty,
        "top_confusions": confusion.most_common(10),
        "min_confidence": min_confidence,
        "unknown_char": unknown_char,
        "plate_format": plate_format,
    }


def _fit_and_select_model(
    X_train: np.ndarray,
    y_train: np.ndarray,
    train_rows: list[dict[str, object]],
    val_rows: list[dict[str, object]],
    train_gt: dict[str, str],
    val_gt: dict[str, str],
    feature_types: tuple[str, ...],
    feature_config: dict[str, object],
) -> tuple[object, dict[str, object]]:
    """Small deterministic grid search on validation only."""
    # Keep grid small for runtime; scaler is always inside pipeline.
    grid: list[dict[str, object]] = [
        {"model_type": "svm", "C": 1.0, "gamma": "scale", "class_weight": None},
        {"model_type": "svm", "C": 4.0, "gamma": "scale", "class_weight": "balanced"},
        {"model_type": "knn", "n_neighbors": 3, "weights": "distance"},
        {"model_type": "knn", "n_neighbors": 5, "weights": "distance"},
        {"model_type": "random_forest", "n_estimators": 200, "max_depth": None, "class_weight": "balanced"},
    ]

    tried: list[dict[str, object]] = []
    best_model = None
    best_info: dict[str, object] | None = None
    plate_format = _infer_plate_format(train_gt)

    for params in grid:
        model = train_character_classifier(X_train, y_train, random_state=RANDOM_STATE, **params)
        # Evaluate on validation only (selection). No test usage here.
        _predict_rows_with_model(val_rows, model, feature_types, feature_config, min_confidence=MIN_CONFIDENCE, unknown_char=UNKNOWN_CHAR, plate_format=plate_format)
        val_metrics = _evaluate_rows(val_rows, val_gt, min_confidence=MIN_CONFIDENCE, unknown_char=UNKNOWN_CHAR, plate_format=plate_format)
        # also compute train metrics for visibility (not for selection)
        _predict_rows_with_model(train_rows, model, feature_types, feature_config, min_confidence=MIN_CONFIDENCE, unknown_char=UNKNOWN_CHAR, plate_format=plate_format)
        train_metrics = _evaluate_rows(train_rows, train_gt, min_confidence=MIN_CONFIDENCE, unknown_char=UNKNOWN_CHAR, plate_format=plate_format)
        info = {
            "params": params,
            "val_char_accuracy": val_metrics["char_accuracy"],
            "val_plate_accuracy": val_metrics["plate_accuracy"],
            "val_alignment_coverage": val_metrics["alignment_coverage"],
            "train_char_accuracy": train_metrics["char_accuracy"],
            "train_plate_accuracy": train_metrics["plate_accuracy"],
        }
        tried.append(info)
        score = (float(val_metrics["char_accuracy"]), float(val_metrics["plate_accuracy"]))
        if best_info is None or score > (float(best_info["val_char_accuracy"]), float(best_info["val_plate_accuracy"])):
            best_info = info
            best_model = model

    assert best_model is not None and best_info is not None
    return best_model, {
        "selected": best_info,
        "tried": tried,
        "plate_format_inferred_from_train": plate_format,
        "format_prior_min_ratio": FORMAT_PRIOR_MIN_RATIO,
    }

def _predict_rows_with_model(
    rows: list[dict[str, object]],
    model: object,
    feature_types: tuple[str, ...],
    feature_config: dict[str, object],
    *,
    min_confidence: float,
    unknown_char: str,
    plate_format: str | None,
) -> None:
    """Fill pred_text/confidence/char predictions for rows in place."""
    for row in rows:
        chars = row.get("characters") or []
        if not isinstance(chars, list) or len(chars) == 0:
            row["pred_text"] = ""
            row["pred_conf_mean"] = 0.0
            row["pred_n_chars"] = 0
            row["pred_details"] = []
            continue
        try:
            rec = recognize_plate_characters(
                chars,
                model,
                feature_types=feature_types,
                feature_config=feature_config,
                return_details=True,
                min_confidence=min_confidence,
                unknown_char=unknown_char,
                plate_format=plate_format,
            )
            if isinstance(rec, dict):
                row["pred_text"] = str(rec.get("text", ""))
                details = rec.get("characters", []) if isinstance(rec.get("characters"), list) else []
                row["pred_details"] = details
                confs = [float(d.get("confidence", 0.0)) for d in details if isinstance(d, dict)]
                row["pred_conf_mean"] = float(sum(confs) / len(confs)) if confs else 0.0
                row["pred_n_chars"] = int(rec.get("n_chars", len(details)))
            else:
                row["pred_text"] = str(rec)
                row["pred_conf_mean"] = 0.0
                row["pred_n_chars"] = len(chars)
                row["pred_details"] = []
        except Exception:
            row["pred_text"] = ""
            row["pred_conf_mean"] = 0.0
            row["pred_n_chars"] = 0
            row["pred_details"] = []


def _save_predictions(split: str, rows: list[dict[str, object]], gt_map: dict[str, str]) -> Path:
    out = PREPROCESSED_ROOT / f"{split}_annotations" / PREDICTIONS_FILENAME
    out.parent.mkdir(parents=True, exist_ok=True)
    fields = ["image", "source", "split", "plate_path", "gt_text", "pred_text", "n_chars_pred", "mean_confidence", "correct_exact"]
    with out.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for row in rows:
            stem = Path(str(row.get("image", ""))).stem
            gt = gt_map.get(stem, "")
            pred = str(row.get("pred_text", ""))
            writer.writerow({
                "image": row.get("image", ""),
                "source": row.get("source", ""),
                "split": split,
                "plate_path": row.get("plate_path", ""),
                "gt_text": gt,
                "pred_text": pred,
                "n_chars_pred": int(row.get("pred_n_chars", 0) or 0),
                "mean_confidence": round(float(row.get("pred_conf_mean", 0.0) or 0.0), 6),
                "correct_exact": int(bool(gt == pred and gt != "")),
            })
    return out


def _save_recognition_debug(rows: list[dict[str, object]], gt_map: dict[str, str], split: str) -> None:
    debug_dir = PREPROCESSED_ROOT / f"{split}_images" / "debug_recognition"
    debug_dir.mkdir(parents=True, exist_ok=True)
    # choose 5 correct and 5 incorrect deterministically
    correct = []
    incorrect = []
    for row in rows:
        stem = Path(str(row.get("image", ""))).stem
        gt = gt_map.get(stem, "")
        pred = str(row.get("pred_text", ""))
        if not gt:
            continue
        entry = (stem, gt, pred, row)
        if pred == gt:
            correct.append(entry)
        else:
            incorrect.append(entry)
    correct = sorted(correct, key=lambda x: x[0])[:5]
    incorrect = sorted(incorrect, key=lambda x: (-(len(x[1])), x[0]))[:5]

    manifest = []
    def _render(entry, kind: str, idx: int):
        stem, gt, pred, row = entry
        plate = row.get("plate_image")
        chars = row.get("characters") if isinstance(row.get("characters"), list) else []
        if not isinstance(plate, np.ndarray):
            return
        canvas = _draw_char_boxes(plate, chars)
        # overlay text
        cv2.putText(canvas, f"GT:{gt}", (3, 15), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 0), 1, cv2.LINE_AA)
        cv2.putText(canvas, f"PR:{pred}", (3, 32), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 255, 255), 1, cv2.LINE_AA)
        name = f"{kind}_{idx:02d}_{stem}.png"
        _imwrite(debug_dir / name, canvas)
        manifest.append({"kind": kind, "name": name, "stem": stem, "gt": gt, "pred": pred, "n_chars": row.get("char_count", 0)})

    for i, e in enumerate(correct, 1):
        _render(e, "correct", i)
    for i, e in enumerate(incorrect, 1):
        _render(e, "incorrect", i)

    with (debug_dir / "manifest.csv").open("w", encoding="utf-8", newline="") as h:
        w = csv.DictWriter(h, fieldnames=["kind", "name", "stem", "gt", "pred", "n_chars"])
        w.writeheader()
        w.writerows(manifest)

# ---------------------------------------------------------------------------
# Existing pipeline (Phase 1-3) + Phase 4 integration
# ---------------------------------------------------------------------------

def _format_split_summary(
    split: str,
    stats: dict[str, int],
    char_counts: list[int],
    *,
    exact_counts: dict[int, int] | None = None,
    reject_hist: dict[str, int] | None = None,
    fallback_plates: int = 0,
    gap_recoveries: int = 0,
) -> str:
    chars = "pending" if SEGMENT_CHARACTERS is None else str(stats["chars"])
    texts = str(stats.get("texts", 0))
    mean_chars = (sum(char_counts) / len(char_counts)) if char_counts else 0.0
    median_chars = _percentile(char_counts, 50.0) if char_counts else 0.0
    in_5_8 = sum(1 for n in char_counts if 5 <= n <= 8)
    pct_5_8 = (100.0 * in_5_8 / len(char_counts)) if char_counts else 0.0
    hist = {
        "0": sum(1 for n in char_counts if n == 0),
        "1-4": sum(1 for n in char_counts if 1 <= n <= 4),
        "5-8": sum(1 for n in char_counts if 5 <= n <= 8),
        ">8": sum(1 for n in char_counts if n > 8),
    }
    exact = exact_counts or {k: sum(1 for n in char_counts if n == k) for k in (5, 6, 7, 8)}
    return (
        f"[split] {split} processed={stats['processed']} "
        f"plates={stats['plates']} chars={chars} texts={texts} "
        f"missing={stats['missing']} failed={stats['failed']} "
        f"mean_chars/plate={mean_chars:.2f} median_chars/plate={median_chars:.1f} "
        f"pct_5_8={pct_5_8:.1f}% hist={hist} exact_5_6_7_8={exact} "
        f"fallback_plates={fallback_plates} gap_recoveries={gap_recoveries} "
        f"reject_causes={reject_hist or {}}"
    )


def _percentile(values: list[int], pct: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    if len(ordered) == 1:
        return float(ordered[0])
    k = (len(ordered) - 1) * (pct / 100.0)
    f = int(k)
    c = min(f + 1, len(ordered) - 1)
    if f == c:
        return float(ordered[f])
    return float(ordered[f] + (ordered[c] - ordered[f]) * (k - f))


def _save_debug_gallery(
    split: str,
    debug_cases: list[dict[str, object]],
    output_dir: Path,
    limit: int = 15,
) -> None:
    if not debug_cases:
        return
    output_dir.mkdir(parents=True, exist_ok=True)
    ranked = sorted(
        debug_cases,
        key=lambda item: (
            int(item.get("char_count", 0)),
            float(item.get("score", 0.0)),
            str(item.get("name", "")),
        ),
    )
    manifest: list[dict[str, object]] = []
    for case in ranked[: max(0, int(limit))]:
        stem = str(case.get("name", "case"))
        plate = case.get("plate")
        binary = case.get("binary")
        chars = case.get("characters", [])
        if isinstance(plate, np.ndarray):
            _imwrite(output_dir / f"{stem}_plate.png", plate)
            overlay = _draw_char_boxes(plate, chars if isinstance(chars, list) else [])
            _imwrite(output_dir / f"{stem}_overlay.png", overlay)
        if isinstance(binary, np.ndarray):
            _imwrite(output_dir / f"{stem}_binary.png", binary)
        manifest.append({
            "name": stem,
            "char_count": int(case.get("char_count", 0)),
            "score": round(float(case.get("score", 0.0)), 4),
            "polarity": case.get("polarity", ""),
            "selected_attempt": case.get("selected_attempt", ""),
        })
    with (output_dir / "manifest.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=["name", "char_count", "score", "polarity", "selected_attempt"])
        writer.writeheader()
        writer.writerows(manifest)


def _run_optional_phases(plate_image: object, found: bool) -> tuple[str, int, list[dict[str, object]], dict[str, object] | None]:
    """Run Phase 3 when available. Phase 4 text is filled later by model.

    Uses SEGMENTATION_PARAMS as single source of truth (shared by phase 3 and
    recognition path) to avoid divergent kwargs.
    """
    if not found or plate_image is None or SEGMENT_CHARACTERS is None:
        return "", 0, [], None
    seg_result = SEGMENT_CHARACTERS(plate_image, return_debug=True, **SEGMENTATION_PARAMS)
    if isinstance(seg_result, tuple) and len(seg_result) == 2:
        characters, debug = seg_result
    else:
        characters, debug = seg_result, None
    characters = list(characters) if characters is not None else []
    return "", len(characters), characters, debug if isinstance(debug, dict) else None


def _process_split(split: str) -> dict[str, object]:
    """Process one split and write phase 1-3 artifacts. Returns rows/stats for Phase 4."""
    sources = _read_source_paths(_split_images_csv(split))
    stats = _empty_stats()
    stats["images"] = len(sources)

    images_dir = PREPROCESSED_ROOT / f"{split}_images"
    annotated_dir = images_dir / ANNOTATED_SUBDIR
    plates_dir = images_dir / PLATES_SUBDIR
    debug_dir = images_dir / "debug_segmentation"
    annotations_dir = PREPROCESSED_ROOT / f"{split}_annotations"
    annotated_dir.mkdir(parents=True, exist_ok=True)
    plates_dir.mkdir(parents=True, exist_ok=True)
    annotations_dir.mkdir(parents=True, exist_ok=True)

    used_stems: set[str] = set()
    rows: list[dict[str, object]] = []
    char_counts: list[int] = []
    debug_cases: list[dict[str, object]] = []
    fallback_plates = 0
    gap_recoveries = 0
    reject_hist: dict[str, int] = {}

    plate_gt = _load_plate_gt_bboxes_pixels(split)
    det_ious: list[float] = []
    det_hits = 0
    det_missed = 0
    det_wrong = 0

    for index, (source_label, source_path) in enumerate(sources, start=1):
        preprocessed_path = _preprocessed_input(split, source_path)
        input_path = source_path
        from_raw = True
        if not input_path.is_file():
            input_path = preprocessed_path
            from_raw = False
        if not input_path.is_file():
            stats["missing"] += 1
            print(f"[warn] Missing input ({index}/{len(sources)}): {source_path}")
            continue

        image = _imread(input_path)
        if image is None:
            stats["failed"] += 1
            print(f"[error] Could not read ({index}/{len(sources)}): {input_path}")
            continue

        try:
            if from_raw or REAPPLY_PREPROCESSING:
                preprocessed = preprocess_image(
                    image,
                    use_clahe=USE_CLAHE,
                    use_bilateral=USE_BILATERAL,
                    clahe_clip_limit=CLAHE_CLIP_LIMIT,
                    clahe_tile_grid_size=CLAHE_TILE_GRID_SIZE,
                    bilateral_d=BILATERAL_D,
                    bilateral_sigma_color=BILATERAL_SIGMA_COLOR,
                    bilateral_sigma_space=BILATERAL_SIGMA_SPACE,
                )
            else:
                preprocessed = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY) if image.ndim == 3 else image

            preprocessed_path.parent.mkdir(parents=True, exist_ok=True)
            if not _imwrite(preprocessed_path, preprocessed):
                stats["failed"] += 1
                print(f"[error] Could not write: {preprocessed_path}")
                continue

            detection = detect_license_plate(
                preprocessed,
                binarize_method=BINARIZE_METHOD,
                block_size=BLOCK_SIZE,
                c=ADAPTIVE_C,
                min_contour_area=MIN_CONTOUR_AREA,
                canny_threshold1=CANNY_THRESHOLD1,
                canny_threshold2=CANNY_THRESHOLD2,
                min_plate_area=MIN_PLATE_AREA,
                aspect_ratio_range=PLATE_ASPECT_RATIO,
                min_rectangularity=MIN_RECTANGULARITY,
                min_score=MIN_DETECTION_SCORE,
                plate_padding=PLATE_PADDING,
                apply_perspective=APPLY_PERSPECTIVE,
            )
            plate_image = detection["plate_crop"]
            _text, char_count, characters, seg_debug = _run_optional_phases(plate_image, bool(detection["found"]))
            if bool(detection.get("used_legacy_fallback")):
                fallback_plates += 1
            if isinstance(seg_debug, dict):
                gap_recoveries += int(len(seg_debug.get("recovered_gaps") or []))
                gd = seg_debug.get("gap_debug") or {}
                if isinstance(gd, dict):
                    reason = str(gd.get("reason", ""))
                    if reason and reason not in ("not_needed", "recovered"):
                        reject_hist[f"gap_debug:{reason}"] = reject_hist.get(f"gap_debug:{reason}", 0) + 1
                for rej in (seg_debug.get("rejected") or []):
                    reason = str((rej or {}).get("reason", "unknown"))
                    reject_hist[reason] = reject_hist.get(reason, 0) + 1
        except (ValueError, TypeError) as exc:
            stats["failed"] += 1
            print(f"[error] Processing failed ({index}/{len(sources)}): {input_path} -> {exc}")
            continue

        stem = _unique_stem(input_path.stem, used_stems)
        annotated_path = annotated_dir / f"{stem}{OUTPUT_EXTENSION}"
        if not _imwrite(annotated_path, draw_plate_bbox(image, detection["bbox"])):
            stats["failed"] += 1
            print(f"[error] Could not write: {annotated_path}")
            continue

        plate_path = ""
        if detection["found"] and plate_image is not None:
            plate_destination = plates_dir / f"{stem}_plate0{OUTPUT_EXTENSION}"
            if _imwrite(plate_destination, plate_image):
                plate_path = str(plate_destination.relative_to(PREPROCESSED_ROOT))
                stats["plates"] += 1
                char_counts.append(int(char_count))
                debug_cases.append({
                    "name": stem,
                    "char_count": int(char_count),
                    "score": float((seg_debug or {}).get("score", {}).get("total", -999.0)) if isinstance(seg_debug, dict) else -999.0,
                    "plate": plate_image,
                    "binary": (seg_debug or {}).get("binary") if isinstance(seg_debug, dict) else None,
                    "characters": characters,
                    "polarity": (seg_debug or {}).get("polarity", "") if isinstance(seg_debug, dict) else "",
                    "selected_attempt": (seg_debug or {}).get("selected_attempt", "") if isinstance(seg_debug, dict) else "",
                })
            else:
                stats["failed"] += 1
                print(f"[error] Could not write: {plate_destination}")

        bbox = detection["bbox"]
        bbox_values = bbox if bbox is not None else (None, None, None, None)
        gt_bbox = plate_gt.get(stem)
        if gt_bbox is not None:
            if bbox is None:
                det_missed += 1
                det_ious.append(0.0)
            else:
                iou = _bbox_iou_xywh((float(bbox[0]), float(bbox[1]), float(bbox[2]), float(bbox[3])), gt_bbox)
                det_ious.append(iou)
                if iou >= 0.5:
                    det_hits += 1
                else:
                    det_wrong += 1
        rows.append({
            "image": annotated_path.name,
            "source": source_label,
            "split": split,
            "found": bool(detection["found"]),
            "bbox_x": bbox_values[0],
            "bbox_y": bbox_values[1],
            "bbox_w": bbox_values[2],
            "bbox_h": bbox_values[3],
            "score": round(float(detection.get("score", 0.0)), 4),
            "candidate_count": int(detection.get("candidate_count", 0)),
            "plate_path": plate_path,
            "text": "",
            "char_count": int(char_count),
            "characters": characters,
            "plate_image": plate_image,
            "pred_text": "",
            "pred_conf_mean": 0.0,
            "pred_n_chars": 0,
            "pred_details": [],
        })
        stats["processed"] += 1
        stats["chars"] += char_count
        stats["texts"] += 0

        if index % 100 == 0 or index == len(sources):
            print(f"[info] {split}: {index}/{len(sources)}")

    _save_debug_gallery(split, debug_cases, debug_dir, limit=15)
    # detections.csv written/updated later after recognition fills text
    exact_counts = {k: sum(1 for n in char_counts if n == k) for k in (5, 6, 7, 8)}
    top_rejects = dict(sorted(reject_hist.items(), key=lambda kv: (-kv[1], kv[0]))[:8])
    if det_ious:
        stats["det_mean_iou"] = float(sum(det_ious) / len(det_ious))
        stats["det_iou_ge_0_5"] = int(sum(1 for v in det_ious if v >= 0.5))
        stats["det_iou_lt_0_5"] = int(sum(1 for v in det_ious if 0 < v < 0.5))
        stats["det_wrong_box"] = int(det_wrong)
        stats["det_missed"] = int(det_missed)
        stats["det_gt_count"] = int(len(det_ious))
        print(f"[det] {split}: mean_iou={stats['det_mean_iou']:.3f} iou>=0.5={stats['det_iou_ge_0_5']}/{stats['det_gt_count']} wrong_box={stats['det_wrong_box']} missed={stats['det_missed']}")
    print(_format_split_summary(split, stats, char_counts, exact_counts=exact_counts, reject_hist=top_rejects, fallback_plates=fallback_plates, gap_recoveries=gap_recoveries))
    return {"split": split, "rows": rows, "stats": stats, "char_counts": char_counts, "fallback_plates": fallback_plates, "gap_recoveries": gap_recoveries, "reject_hist": top_rejects}


def _write_results(path: Path, rows: list[dict[str, object]]) -> None:
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=RESULT_FIELDS)
        writer.writeheader()
        for row in rows:
            writer.writerow({k: row.get(k, "") for k in RESULT_FIELDS})

def _model_artifact_path() -> Path:
    return PREPROCESSED_ROOT / MODEL_DIRNAME / MODEL_FILENAME


def _load_or_train_model(
    train_rows: list[dict[str, object]],
    val_rows: list[dict[str, object]],
    train_gt: dict[str, str],
    val_gt: dict[str, str],
) -> tuple[object, dict[str, object], tuple[str, ...], dict[str, object], str | None]:
    feature_types, feature_note = _available_feature_types()
    feature_config = _feature_config(feature_types)
    plate_format = _infer_plate_format(train_gt)

    # Deterministic config hash (includes train identity and feature/model config)
    train_ids = sorted([Path(str(r.get("image", ""))).stem for r in train_rows])
    cfg_payload = {
        "feature_types": list(feature_types),
        "feature_config": feature_config,
        "random_state": RANDOM_STATE,
        "min_confidence": MIN_CONFIDENCE,
        "unknown_char": UNKNOWN_CHAR,
        "plate_format_inferred_from_train": plate_format,
        "grid": "v1_svm_knn_rf_small",
        "train_ids": train_ids,
        "format_prior_min_ratio": FORMAT_PRIOR_MIN_RATIO,
        # include pipeline configs that change training data distribution
        "segmentation_params": SEGMENTATION_PARAMS,
        "detection_params": DETECTION_PARAMS,
    }
    cfg_hash = _config_hash(cfg_payload)
    model_path = _model_artifact_path()
    model_path.parent.mkdir(parents=True, exist_ok=True)

    if model_path.is_file():
        try:
            artifact = load_model(str(model_path))
            meta = artifact.get("metadata") or {}
            if meta.get("config_hash") == cfg_hash:
                print(f"[phase4] Reusing model artifact (config hash match): {model_path}")
                return artifact["model"], meta, tuple(meta.get("feature_types", feature_types)), dict(meta.get("feature_config", feature_config)), meta.get("plate_format")
            print(f"[phase4] Existing model config hash mismatch; retraining. ({model_path})")
        except Exception as exc:
            print(f"[phase4] Could not reuse model artifact ({exc}); retraining.")

    print(f"[phase4] Feature types: {feature_types} ({feature_note})")
    X_train, y_train, ds_stats = _collect_train_character_dataset(train_rows, train_gt, feature_types, feature_config)
    print(
        "[phase4] Train char dataset: "
        f"used_plates={ds_stats['used_plates']} discarded={ds_stats['discarded_plates']} "
        f"chars={ds_stats['used_char_samples']} classes={len(np.unique(y_train))} "
        f"reasons={ds_stats['discard_reasons']}"
    )

    model, selection = _fit_and_select_model(X_train, y_train, train_rows, val_rows, train_gt, val_gt, feature_types, feature_config)
    selected = selection["selected"]["params"]
    print(
        "[phase4] Selected model (validation only): "
        f"{selected} val_char_acc={selection['selected']['val_char_accuracy']:.4f} "
        f"val_plate_acc={selection['selected']['val_plate_accuracy']:.4f}"
    )

    metadata = {
        "config_hash": cfg_hash,
        "feature_types": list(feature_types),
        "feature_config": feature_config,
        "feature_note": feature_note,
        "feature_dim": int(X_train.shape[1]),
        "feature_dim_expected": int(feature_vector_size(feature_types, feature_config)),
        "random_state": RANDOM_STATE,
        "plate_format": plate_format,
        "min_confidence": MIN_CONFIDENCE,
        "unknown_char": UNKNOWN_CHAR,
        "train_dataset": ds_stats,
        "selection": selection,
        "alphabet_train": sorted(set(str(c) for c in y_train.tolist())),
    }
    save_model(str(model_path), model, metadata)
    print(f"[phase4] Saved model artifact: {model_path}")
    return model, metadata, feature_types, feature_config, plate_format


def _print_metrics_table(metrics: dict[str, dict[str, object]]) -> None:
    print("[phase4] Metrics by split (test evaluated once with frozen selected model):")
    print("split\timages\tchar_acc\tplate_acc\talign_cov\taligned_plates\timages_with_gt")
    for split in SPLITS:
        m = metrics.get(split, {})
        print(
            f"{split}\t{m.get('images',0)}\t{float(m.get('char_accuracy',0.0)):.4f}\t"
            f"{float(m.get('plate_accuracy',0.0)):.4f}\t{float(m.get('alignment_coverage',0.0)):.4f}\t"
            f"{m.get('aligned_plates',0)}\t{m.get('images_with_gt',0)}"
        )


def _print_examples(rows: list[dict[str, object]], gt_map: dict[str, str], split: str) -> None:
    correct = []
    incorrect = []
    for row in rows:
        stem = Path(str(row.get("image", ""))).stem
        gt = gt_map.get(stem, "")
        pred = str(row.get("pred_text", ""))
        if not gt:
            continue
        item = (stem, gt, pred)
        if gt == pred:
            correct.append(item)
        else:
            incorrect.append(item)
    print(f"[phase4] {split} examples correct={len(correct)} incorrect={len(incorrect)}")
    for stem, gt, pred in sorted(correct)[:5]:
        print(f"  [ok] {stem} gt={gt} pred={pred}")
    for stem, gt, pred in sorted(incorrect)[:5]:
        print(f"  [bad] {stem} gt={gt} pred={pred}")


def main() -> None:
    random.seed(RANDOM_STATE)
    np.random.seed(RANDOM_STATE)

    # Load GT first so we fail clearly before expensive work if labels missing.
    gt_maps = {split: _load_split_ground_truth(split) for split in SPLITS}

    split_results: dict[str, dict[str, object]] = {}
    for split in SPLITS:
        split_results[split] = _process_split(split)

    if SEGMENT_CHARACTERS is None:
        raise RuntimeError(
            "Phase 4 requires segmentation (src.features.segmentation.segment_characters). "
            "Segmentation module/function not available."
        )

    train_rows = split_results["train"]["rows"]
    val_rows = split_results["validation"]["rows"]
    test_rows = split_results["test"]["rows"]

    model, metadata, feature_types, feature_config, plate_format = _load_or_train_model(
        train_rows, val_rows, gt_maps["train"], gt_maps["validation"]
    )

    # Predict with frozen model. Validation was used for selection only; test is evaluated once here.
    for split in SPLITS:
        _predict_rows_with_model(
            split_results[split]["rows"],
            model,
            feature_types,
            feature_config,
            min_confidence=MIN_CONFIDENCE,
            unknown_char=UNKNOWN_CHAR,
            plate_format=plate_format,
        )
        # copy pred_text into detections text for compatibility
        for row in split_results[split]["rows"]:
            row["text"] = row.get("pred_text", "")
        _write_results(PREPROCESSED_ROOT / f"{split}_annotations" / RESULTS_FILENAME, split_results[split]["rows"])
        _save_predictions(split, split_results[split]["rows"], gt_maps[split])
        _save_recognition_debug(split_results[split]["rows"], gt_maps[split], split)

    metrics = {}
    for split in SPLITS:
        m = _evaluate_rows(
            split_results[split]["rows"],
            gt_maps[split],
            min_confidence=MIN_CONFIDENCE,
            unknown_char=UNKNOWN_CHAR,
            plate_format=plate_format,
        )
        # include pipeline/segmentation/detection stats for diagnosis (same run)
        stats = dict(split_results[split].get("stats", {}))
        # don't duplicate bulky nested objects beyond what's useful
        m["pipeline_stats"] = stats
        metrics[split] = m

    metrics_out = {
        "config": {
            "feature_types": list(feature_types),
            "feature_config": feature_config,
            "random_state": RANDOM_STATE,
            "min_confidence": MIN_CONFIDENCE,
            "unknown_char": UNKNOWN_CHAR,
            "plate_format_inferred_from_train": plate_format,
            "model_artifact": str(_model_artifact_path().relative_to(REPO_ROOT)),
            "segmentation_params": SEGMENTATION_PARAMS,
            "detection_params": DETECTION_PARAMS,
        },
        "model_metadata": metadata,
        "splits": metrics,
    }
    metrics_path = PREPROCESSED_ROOT / METRICS_FILENAME
    metrics_path.parent.mkdir(parents=True, exist_ok=True)
    metrics_path.write_text(json.dumps(metrics_out, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"[phase4] Saved metrics: {metrics_path}")
    print(f"[phase4] Model artifact: {_model_artifact_path()}")
    _print_metrics_table(metrics)
    for split in SPLITS:
        _print_examples(split_results[split]["rows"], gt_maps[split], split)

    # honest target check
    val = metrics["validation"]
    print(
        "[phase4] Targets (validation): "
        f"char_acc>=0.90 -> {float(val['char_accuracy']):.4f} ; "
        f"plate_acc>=0.60 -> {float(val['plate_accuracy']):.4f}"
    )
    if float(val["char_accuracy"]) < 0.90 or float(val["plate_accuracy"]) < 0.60:
        print("[phase4] Target not met. Report is honest; likely causes: segmentation/GT alignment coverage, feature separability, or class imbalance.")
    else:
        print("[phase4] Target met on validation (frozen before test evaluation).")

    print("[done] Phase 4 pipeline completed")


if __name__ == "__main__":
    main()
