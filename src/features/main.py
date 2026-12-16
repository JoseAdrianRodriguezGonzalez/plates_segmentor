"""License-plate pipeline entry point.

Runs the implemented phases for every image of each dataset split and saves
the artifacts under ``data/preprocessed``. Phase 3 (segmentation) and Phase 4
(recognition) are connected when their modules exist; otherwise they are
reported as pending.

Run without arguments from ``src/features``::

    cd src/features
    python main.py

Outputs, per split:
    <split>_images/annotated/<base>.png
    <split>_images/plates/<base>_plate<k>.png
    <split>_annotations/detections.csv
"""

from __future__ import annotations

import csv
import importlib
import sys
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
RECOGNIZE_PLATE = _load_optional_phase(
    "src.features.recognition", "recognize_plate"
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
    """Read unique ``(raw_path, resolved_path)`` pairs from a split CSV.

    Raises:
        FileNotFoundError: If the split CSV does not exist.
        ValueError: If the CSV has no ``image_path`` column.
    """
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
    """Map a raw dataset image to its preprocessed input path.

    Raises:
        ValueError: If the image is not under ``data/raw/cars/images``.
    """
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
    """Return zeroed counters for one split."""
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
    """Return ``base`` or a deterministic suffix when it is already used."""
    stem = base
    suffix = 2
    while stem in used:
        stem = f"{base}_{suffix}"
        suffix += 1
    used.add(stem)
    return stem


def _imread(path: Path) -> np.ndarray | None:
    """Read an image robustly, including non-ASCII paths."""
    try:
        data = np.fromfile(str(path), dtype=np.uint8)
    except OSError:
        return None
    if data.size == 0:
        return None
    return cv2.imdecode(data, cv2.IMREAD_COLOR)


def _imwrite(path: Path, image: np.ndarray) -> bool:
    """Write a PNG image robustly, including non-ASCII paths."""
    success, buffer = cv2.imencode(OUTPUT_EXTENSION, image)
    if not success:
        return False
    try:
        buffer.tofile(str(path))
    except OSError:
        return False
    return True


def _draw_char_boxes(image: np.ndarray, characters: list[dict[str, object]]) -> np.ndarray:
    """Draw character bboxes on a BGR copy for debug galleries."""
    canvas = image.copy() if image.ndim == 3 else cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
    for item in characters:
        bbox = item.get("bbox")
        if not bbox or len(bbox) != 4:
            continue
        x, y, w, h = (int(v) for v in bbox)
        cv2.rectangle(canvas, (x, y), (x + w, y + h), (0, 255, 0), 1)
    return canvas


def _run_optional_phases(
    plate_image: object,
    found: bool,
) -> tuple[str, int, list[dict[str, object]], dict[str, object] | None]:
    """Run Phase 3/4 when available.

    Returns ``(text, char_count, characters, debug)``. Debug is only populated
    when segmentation is available.
    """
    if not found or plate_image is None or SEGMENT_CHARACTERS is None:
        return "", 0, [], None
    seg_result = SEGMENT_CHARACTERS(plate_image, return_debug=True)
    if isinstance(seg_result, tuple) and len(seg_result) == 2:
        characters, debug = seg_result
    else:
        characters, debug = seg_result, None
    characters = list(characters) if characters is not None else []
    char_count = len(characters)
    text = ""
    if RECOGNIZE_PLATE is not None:
        recognized = RECOGNIZE_PLATE(characters)
        text = "" if recognized is None else str(recognized)
    return text, char_count, characters, debug if isinstance(debug, dict) else None


def _write_results(path: Path, rows: list[dict[str, object]]) -> None:
    """Write the per-image results CSV for one split."""
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=RESULT_FIELDS)
        writer.writeheader()
        writer.writerows(rows)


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
    """Format the per-split summary line."""
    chars = "pending" if SEGMENT_CHARACTERS is None else str(stats["chars"])
    recognition_ready = (
        SEGMENT_CHARACTERS is not None and RECOGNIZE_PLATE is not None
    )
    texts = str(stats["texts"]) if recognition_ready else "pending"
    mean_chars = (sum(char_counts) / len(char_counts)) if char_counts else 0.0
    median_chars = _percentile(char_counts, 50.0)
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


def _save_debug_gallery(
    split: str,
    debug_cases: list[dict[str, object]],
    output_dir: Path,
    limit: int = 15,
) -> None:
    """Save a deterministic gallery of worst segmentation cases for review."""
    if not debug_cases:
        return
    output_dir.mkdir(parents=True, exist_ok=True)
    # Worst first: fewer chars, then lower score.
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
        manifest.append(
            {
                "name": stem,
                "char_count": int(case.get("char_count", 0)),
                "score": round(float(case.get("score", 0.0)), 4),
                "polarity": case.get("polarity", ""),
                "selected_attempt": case.get("selected_attempt", ""),
            }
        )
    with (output_dir / "manifest.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=["name", "char_count", "score", "polarity", "selected_attempt"])
        writer.writeheader()
        writer.writerows(manifest)


def _process_split(split: str) -> None:
    """Process one split and write its annotated images, plates and CSV."""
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

    for index, (source_label, source_path) in enumerate(sources, start=1):
        preprocessed_path = _preprocessed_input(split, source_path)
        input_path = source_path
        from_raw = True
        if not input_path.is_file():
            # Fallback for environments that already have preprocessed PNGs.
            input_path = preprocessed_path
            from_raw = False
        if not input_path.is_file():
            stats["missing"] += 1
            print(f"[warn] Missing input ({index}/{len(sources)}): {source_path}")
            continue

        image = _imread(input_path)
        if image is None:
            stats["failed"] += 1
            print(
                f"[error] Could not read ({index}/{len(sources)}): {input_path}"
            )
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
                # Input is an already preprocessed PNG from data/preprocessed.
                preprocessed = (
                    cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
                    if image.ndim == 3
                    else image
                )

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
            text, char_count, characters, seg_debug = _run_optional_phases(
                plate_image,
                bool(detection["found"]),
            )
            if bool(detection.get("used_legacy_fallback")):
                fallback_plates += 1
            if isinstance(seg_debug, dict):
                gap_recoveries += int(len(seg_debug.get("recovered_gaps") or []))
                for rej in (seg_debug.get("rejected") or []):
                    reason = str((rej or {}).get("reason", "unknown"))
                    reject_hist[reason] = reject_hist.get(reason, 0) + 1
        except (ValueError, TypeError) as exc:
            stats["failed"] += 1
            print(
                f"[error] Processing failed ({index}/{len(sources)}): "
                f"{input_path} -> {exc}"
            )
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
                plate_path = str(
                    plate_destination.relative_to(PREPROCESSED_ROOT)
                )
                stats["plates"] += 1
                char_counts.append(int(char_count))
                debug_cases.append(
                    {
                        "name": stem,
                        "char_count": int(char_count),
                        "score": float((seg_debug or {}).get("score", {}).get("total", -999.0)) if isinstance(seg_debug, dict) else -999.0,
                        "plate": plate_image,
                        "binary": (seg_debug or {}).get("binary") if isinstance(seg_debug, dict) else None,
                        "characters": characters,
                        "polarity": (seg_debug or {}).get("polarity", "") if isinstance(seg_debug, dict) else "",
                        "selected_attempt": (seg_debug or {}).get("selected_attempt", "") if isinstance(seg_debug, dict) else "",
                    }
                )
            else:
                stats["failed"] += 1
                print(f"[error] Could not write: {plate_destination}")

        bbox = detection["bbox"]
        bbox_values = bbox if bbox is not None else (None, None, None, None)
        rows.append(
            {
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
                "text": text,
            }
        )
        stats["processed"] += 1
        stats["chars"] += char_count
        stats["texts"] += 1 if text else 0

        if index % 100 == 0 or index == len(sources):
            print(f"[info] {split}: {index}/{len(sources)}")

    _save_debug_gallery(split, debug_cases, debug_dir, limit=15)
    _write_results(annotations_dir / RESULTS_FILENAME, rows)
    exact_counts = {k: sum(1 for n in char_counts if n == k) for k in (5, 6, 7, 8)}
    # keep reject histogram compact for logs
    top_rejects = dict(sorted(reject_hist.items(), key=lambda kv: (-kv[1], kv[0]))[:8])
    print(_format_split_summary(split, stats, char_counts, exact_counts=exact_counts, reject_hist=top_rejects, fallback_plates=fallback_plates, gap_recoveries=gap_recoveries))


def main() -> None:
    """Run the pipeline for every dataset split."""
    for split in SPLITS:
        _process_split(split)

    pending = []
    if SEGMENT_CHARACTERS is None:
        pending.append("segmentation")
    if RECOGNIZE_PLATE is None:
        pending.append("recognition")
    if pending:
        print(f"[done] Pending phases: {', '.join(pending)}")
    else:
        print("[done] All phases completed")


if __name__ == "__main__":
    main()
