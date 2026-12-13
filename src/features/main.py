"""Phase 1 entry point: preprocess every license-plate image in the dataset.

This script reads all images from the dataset folder, runs the Phase 1
preprocessing pipeline (grayscale -> CLAHE -> bilateral filter) defined in
``src/features/preprocessing.py``, and writes the results to
``data/preprocessed`` (created automatically when missing).

Usage (from the repository root):
    python -m src.features.main
    python src/features/main.py

Optional arguments:
    --input   Source images directory (default: data/lps/images if it exists,
              otherwise data/raw/lps/images).
    --output  Destination directory (default: data/preprocessed).
    --ext     Extension used for saved images (default: .png).
    --no-clahe / --no-bilateral   Disable a preprocessing step.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import cv2
import numpy as np

try:  # Imported as part of the ``src.features`` package.
    from .preprocessing import preprocess_image
except ImportError:  # Executed directly: ``python src/features/main.py``.
    _REPO_ROOT = Path(__file__).resolve().parents[2]
    if str(_REPO_ROOT) not in sys.path:
        sys.path.insert(0, str(_REPO_ROOT))
    from src.features.preprocessing import preprocess_image


SUPPORTED_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}


def _default_input_dir(repo_root: Path) -> Path:
    """Return the first existing default input directory."""
    candidates = (
        repo_root / "data" / "lps" / "images",
        repo_root / "data" / "raw" / "lps" / "images",
    )
    for candidate in candidates:
        if candidate.is_dir():
            return candidate
    return candidates[0]


def _imread(path: Path) -> np.ndarray | None:
    """Read an image robustly, including non-ASCII paths."""
    try:
        data = np.fromfile(str(path), dtype=np.uint8)
    except OSError:
        return None
    if data.size == 0:
        return None
    return cv2.imdecode(data, cv2.IMREAD_COLOR)


def _imwrite(path: Path, image: np.ndarray, extension: str) -> bool:
    """Write an image robustly, including non-ASCII paths."""
    params: list[int] = []
    if extension in {".jpg", ".jpeg"}:
        params = [cv2.IMWRITE_JPEG_QUALITY, 95]
    success, buffer = cv2.imencode(extension, image, params)
    if not success:
        return False
    try:
        buffer.tofile(str(path))
    except OSError:
        return False
    return True


def iter_images(input_dir: Path) -> list[Path]:
    """List every supported image under ``input_dir`` recursively, sorted."""
    if not input_dir.is_dir():
        return []
    return sorted(
        path
        for path in input_dir.rglob("*")
        if path.is_file() and path.suffix.lower() in SUPPORTED_EXTENSIONS
    )


def preprocess_dataset(
    input_dir: Path,
    output_dir: Path,
    extension: str = ".png",
    use_clahe: bool = True,
    use_bilateral: bool = True,
) -> dict[str, int]:
    """Preprocess every image in ``input_dir`` into ``output_dir``.

    The relative directory structure of the dataset is preserved so images with
    the same filename in different countries/categories do not collide.

    Returns:
        dict[str, int]: Counters with ``processed``, ``skipped`` and ``failed``.
    """
    if extension and not extension.startswith("."):
        extension = f".{extension}"
    extension = extension.lower()

    images = iter_images(input_dir)
    stats = {"processed": 0, "skipped": 0, "failed": 0}

    if not images:
        print(f"[warn] No supported images found in: {input_dir}")
        return stats

    output_dir.mkdir(parents=True, exist_ok=True)
    print(f"[info] Input:  {input_dir}")
    print(f"[info] Output: {output_dir}")
    print(f"[info] Images: {len(images)}")

    for index, image_path in enumerate(images, start=1):
        relative_path = image_path.relative_to(input_dir).with_suffix(extension)
        destination = output_dir / relative_path

        image = _imread(image_path)
        if image is None:
            stats["skipped"] += 1
            print(f"[warn] Could not read ({index}/{len(images)}): {image_path}")
            continue

        try:
            preprocessed = preprocess_image(
                image,
                use_clahe=use_clahe,
                use_bilateral=use_bilateral,
            )
        except (ValueError, TypeError) as exc:
            stats["failed"] += 1
            print(f"[error] Preprocessing failed ({index}/{len(images)}): "
                  f"{image_path} -> {exc}")
            continue

        destination.parent.mkdir(parents=True, exist_ok=True)
        if not _imwrite(destination, preprocessed, extension):
            stats["failed"] += 1
            print(f"[error] Could not write ({index}/{len(images)}): {destination}")
            continue

        stats["processed"] += 1
        if index % 100 == 0 or index == len(images):
            print(f"[info] Progress: {index}/{len(images)}")

    print(
        "[done] "
        f"processed={stats['processed']} "
        f"skipped={stats['skipped']} "
        f"failed={stats['failed']}"
    )
    return stats


def build_arg_parser() -> argparse.ArgumentParser:
    """Build the command-line argument parser."""
    repo_root = Path(__file__).resolve().parents[2]
    parser = argparse.ArgumentParser(
        description="Run Phase 1 preprocessing over the license-plate dataset.",
    )
    parser.add_argument(
        "--input",
        type=Path,
        default=_default_input_dir(repo_root),
        help="Source images directory (searched recursively).",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=repo_root / "data" / "preprocessed",
        help="Destination directory for preprocessed images.",
    )
    parser.add_argument(
        "--ext",
        type=str,
        default=".png",
        help="Extension used when saving images (default: .png).",
    )
    parser.add_argument(
        "--no-clahe",
        action="store_true",
        help="Disable CLAHE contrast enhancement.",
    )
    parser.add_argument(
        "--no-bilateral",
        action="store_true",
        help="Disable bilateral noise filtering.",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    """CLI entry point. Returns a shell exit code."""
    parser = build_arg_parser()
    args = parser.parse_args(argv)

    stats = preprocess_dataset(
        input_dir=args.input.resolve(),
        output_dir=args.output.resolve(),
        extension=args.ext,
        use_clahe=not args.no_clahe,
        use_bilateral=not args.no_bilateral,
    )
    return 0 if stats["failed"] == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
