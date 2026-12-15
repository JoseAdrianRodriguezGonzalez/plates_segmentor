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


def _run_optional_phases(
    plate_image: object,
    found: bool,
) -> tuple[str, int]:
    """Run Phase 3/4 when available and return ``(text, char_count)``."""
    if not found or plate_image is None or SEGMENT_CHARACTERS is None:
        return "", 0
    characters = SEGMENT_CHARACTERS(plate_image)
    char_count = len(characters)  # type: ignore[arg-type]
    if RECOGNIZE_PLATE is None:
        return "", char_count
    recognized = RECOGNIZE_PLATE(characters)
    return ("" if recognized is None else str(recognized)), char_count


def _write_results(path: Path, rows: list[dict[str, object]]) -> None:
    """Write the per-image results CSV for one split."""
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=RESULT_FIELDS)
        writer.writeheader()
        writer.writerows(rows)


def _format_split_summary(split: str, stats: dict[str, int]) -> str:
    """Format the per-split summary line."""
    chars = "pending" if SEGMENT_CHARACTERS is None else str(stats["chars"])
    recognition_ready = (
        SEGMENT_CHARACTERS is not None and RECOGNIZE_PLATE is not None
    )
    texts = str(stats["texts"]) if recognition_ready else "pending"
    return (
        f"[split] {split} processed={stats['processed']} "
        f"plates={stats['plates']} chars={chars} texts={texts} "
        f"missing={stats['missing']} failed={stats['failed']}"
    )


def _process_split(split: str) -> None:
    """Process one split and write its annotated images, plates and CSV."""
    sources = _read_source_paths(SPLITS_DIR / f"{split}_images.csv")
    stats = _empty_stats()
    stats["images"] = len(sources)

    images_dir = PREPROCESSED_ROOT / f"{split}_images"
    annotated_dir = images_dir / ANNOTATED_SUBDIR
    plates_dir = images_dir / PLATES_SUBDIR
    annotations_dir = PREPROCESSED_ROOT / f"{split}_annotations"
    annotated_dir.mkdir(parents=True, exist_ok=True)
    plates_dir.mkdir(parents=True, exist_ok=True)
    annotations_dir.mkdir(parents=True, exist_ok=True)

    used_stems: set[str] = set()
    rows: list[dict[str, object]] = []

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
            text, char_count = _run_optional_phases(
                plate_image,
                bool(detection["found"]),
            )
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

    _write_results(annotations_dir / RESULTS_FILENAME, rows)
    print(_format_split_summary(split, stats))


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
