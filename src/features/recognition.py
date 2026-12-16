"""Character normalization and feature extraction for Phase 4 (recognition).

This module defines the shared normalization contract used by all feature
extractors (HOG/LBP/geometric) so every descriptor sees the same input.

Size convention (IMPORTANT, used consistently across Phase 4):
    ``size`` is ``(width, height)`` in pixels, OpenCV-style.
    The default is ``(32, 64)`` meaning 32 pixels wide (x) and 64 pixels high (y).
    NumPy image arrays returned/consumed have shape ``(height, width)`` i.e.
    ``(64, 32)`` for the default. All feature extractors must pass/expect the
    same ``(width, height)`` convention and must not transpose it.
"""

from __future__ import annotations

from typing import Literal

import cv2
import numpy as np

from .preprocessing import to_grayscale
from .segmentation import select_binary_polarity


Polarity = Literal["auto", "dark_on_light", "light_on_dark", "normal", "inverted"]


def _validate_size(size: tuple[int, int]) -> tuple[int, int]:
    if (
        not isinstance(size, (tuple, list))
        or len(size) != 2
        or not all(isinstance(v, int) and not isinstance(v, bool) for v in size)
    ):
        raise ValueError(
            f"size must be a tuple/list of 2 integers (width, height), got {size!r}."
        )
    width, height = int(size[0]), int(size[1])
    if width < 4 or height < 4:
        raise ValueError(
            f"size must be at least (4, 4) (width, height), got {(width, height)!r}."
        )
    return width, height


def _validate_character_image(image: np.ndarray) -> np.ndarray:
    """Validate and return a grayscale uint8 character image."""
    if not isinstance(image, np.ndarray):
        raise ValueError(f"image must be a numpy.ndarray, got {type(image).__name__}.")
    if image.size == 0:
        raise ValueError("image must not be empty.")
    if image.ndim not in (2, 3):
        raise ValueError(
            f"image must be a 2D grayscale or 3D color image, got shape {image.shape!r}."
        )
    if image.ndim == 3 and image.shape[2] not in (3, 4):
        raise ValueError(
            "Color image must have 3 (BGR) or 4 (BGRA) channels, "
            f"got shape {image.shape!r}."
        )

    gray = to_grayscale(image)
    if gray.ndim != 2:
        raise ValueError(f"Grayscale conversion failed; expected 2D image, got {gray.shape!r}.")
    h, w = gray.shape[:2]
    if h < 4 or w < 4:
        raise ValueError(
            f"Character image is too small to normalize reliably: got {w}x{h} (width x height), minimum is 4x4."
        )
    if not np.any(gray != gray.flat[0]):
        # Constant image is allowed only if non-empty; it carries no stroke info but is deterministic.
        # Keep it, normalization/polarity will handle it explicitly.
        pass
    if gray.dtype != np.uint8:
        gray = np.clip(gray, 0, 255).astype(np.uint8)
    return gray


def _border_foreground_ratio(binary: np.ndarray, margin: int = 1) -> float:
    h, w = binary.shape[:2]
    m = max(1, min(int(margin), h // 2 if h > 2 else 1, w // 2 if w > 2 else 1))
    border = np.zeros((h, w), dtype=bool)
    border[:m, :] = True
    border[h - m:, :] = True
    border[:, :m] = True
    border[:, w - m:] = True
    fg = binary > 0
    if not np.any(border):
        return float(fg.mean())
    return float(fg[border].mean())


def _otsu_binary(gray: np.ndarray) -> np.ndarray:
    """Return uint8 binary image (0/255) using Otsu."""
    blur = cv2.GaussianBlur(gray, (3, 3), 0)
    _thr, binary = cv2.threshold(blur, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    return binary.astype(np.uint8)


def _decide_polarity(gray: np.ndarray, polarity: str) -> tuple[np.ndarray, str]:
    """Return (binary_uint8, resolved_polarity) with foreground=255, background=0.

    Supported polarity values:
    - "auto": choose the polarity where foreground touches the border less and
      foreground ratio is plausible (shared logic with segmentation via
      select_binary_polarity + border-ratio fallback).
    - "normal" / "light_on_dark": assume character is already lighter than bg.
    - "inverted" / "dark_on_light": invert so dark strokes become foreground.
    """
    if not isinstance(polarity, str):
        raise ValueError(f"polarity must be a string, got {type(polarity).__name__}.")
    pol = polarity.strip().lower()
    valid = {"auto", "normal", "inverted", "light_on_dark", "dark_on_light"}
    if pol not in valid:
        raise ValueError(f"Unsupported polarity {polarity!r}. Supported: {sorted(valid)}")

    binary = _otsu_binary(gray)

    if pol in {"normal", "light_on_dark"}:
        return binary, "normal"
    if pol in {"inverted", "dark_on_light"}:
        return cv2.bitwise_not(binary), "inverted"

    # auto: use segmentation's objective selector first (same convention).
    try:
        selected, resolved, _info = select_binary_polarity(binary, border_margin=max(1, min(gray.shape[:2]) // 20))
        return selected.astype(np.uint8), str(resolved)
    except Exception:
        # Deterministic fallback: foreground should be minority and not border-dominant.
        inv = cv2.bitwise_not(binary)
        b_fg = float((binary > 0).mean())
        i_fg = float((inv > 0).mean())
        b_border = _border_foreground_ratio(binary)
        i_border = _border_foreground_ratio(inv)

        def score(fg: float, border: float) -> float:
            # prefer fg 5%-60%, low border fg
            fg_penalty = 0.0 if 0.05 <= fg <= 0.60 else min(abs(fg - 0.05), abs(fg - 0.60))
            return -(border * 2.0 + fg_penalty)

        if score(i_fg, i_border) > score(b_fg, b_border):
            return inv, "inverted"
        return binary, "normal"


def normalize_character_image(
    image: np.ndarray,
    size: tuple[int, int] = (32, 64),
    padding: int = 2,
    keep_aspect_ratio: bool = True,
    polarity: Polarity = "auto",
    binarize: bool = False,
) -> np.ndarray:
    """Normalize a character crop into a fixed-size uint8 image.

    This is the ONLY normalization used by Phase 4 feature extractors.

    Args:
        image: Character image (grayscale or BGR/BGRA numpy array).
        size: Target size as ``(width, height)`` in pixels. Default ``(32, 64)``.
            Output array shape is ``(height, width)``.
        padding: Padding (pixels) inside the target canvas on each side.
        keep_aspect_ratio: Preserve aspect ratio when resizing and center with
            background padding.
        polarity: Foreground polarity. ``"auto"`` decides using border/foreground
            statistics (consistent with segmentation). Output convention:
            foreground (character strokes) = 255, background = 0.
        binarize: If True, return Otsu-binarized uint8 image (0/255).

    Returns:
        np.ndarray: uint8 image of shape ``(height, width)`` with exact target size.

    Raises:
        ValueError: for invalid image/parameters.
    """
    out_w, out_h = _validate_size(size)
    if not isinstance(padding, int) or isinstance(padding, bool) or padding < 0:
        raise ValueError(f"padding must be an integer >= 0, got {padding!r}.")
    if not isinstance(keep_aspect_ratio, bool):
        raise ValueError(
            f"keep_aspect_ratio must be a boolean, got {type(keep_aspect_ratio).__name__}."
        )
    if not isinstance(binarize, bool):
        raise ValueError(f"binarize must be a boolean, got {type(binarize).__name__}.")

    gray = _validate_character_image(image)
    binary, _resolved = _decide_polarity(gray, polarity)

    # Crop to foreground bounding box to avoid wasting canvas on background.
    ys, xs = np.where(binary > 0)
    if len(xs) == 0 or len(ys) == 0:
        # No foreground detected: return deterministic blank canvas.
        canvas = np.zeros((out_h, out_w), dtype=np.uint8)
        return canvas

    x0, x1 = int(xs.min()), int(xs.max()) + 1
    y0, y1 = int(ys.min()), int(ys.max()) + 1
    fg_crop = binary[y0:y1, x0:x1]
    crop_h, crop_w = fg_crop.shape[:2]
    if crop_h < 1 or crop_w < 1:
        return np.zeros((out_h, out_w), dtype=np.uint8)

    inner_w = out_w - 2 * padding
    inner_h = out_h - 2 * padding
    if inner_w < 1 or inner_h < 1:
        raise ValueError(
            f"padding {padding} leaves no room for content in target size {(out_w, out_h)!r}."
        )

    if keep_aspect_ratio:
        scale = min(inner_w / float(crop_w), inner_h / float(crop_h))
        new_w = max(1, int(round(crop_w * scale)))
        new_h = max(1, int(round(crop_h * scale)))
    else:
        new_w, new_h = inner_w, inner_h

    new_w = min(new_w, inner_w)
    new_h = min(new_h, inner_h)

    interp = cv2.INTER_AREA if (new_w < crop_w or new_h < crop_h) else cv2.INTER_LINEAR
    resized = cv2.resize(fg_crop, (new_w, new_h), interpolation=interp)

    # Canvas background is 0 (background). Foreground is 255.
    canvas = np.zeros((out_h, out_w), dtype=np.uint8)
    x_off = padding + (inner_w - new_w) // 2
    y_off = padding + (inner_h - new_h) // 2
    canvas[y_off:y_off + new_h, x_off:x_off + new_w] = resized

    if binarize:
        # Re-binarize to enforce strict 0/255 after interpolation.
        _t, canvas = cv2.threshold(canvas, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)

    canvas = canvas.astype(np.uint8, copy=False)
    if canvas.shape != (out_h, out_w):
        raise RuntimeError(
            f"normalize_character_image produced wrong shape {canvas.shape!r}, expected {(out_h, out_w)!r}."
        )
    return canvas


def _expected_hog_feature_size(
    image_shape: tuple[int, int],
    orientations: int,
    pixels_per_cell: tuple[int, int],
    cells_per_block: tuple[int, int],
) -> int:
    """Compute expected HOG vector length for skimage.feature.hog (default settings).

    For an image of (height,width) and given HOG params (no block stride override,
    standard block normalization), the feature count is:
        cells_y = height // cell_h
        cells_x = width  // cell_w
        blocks_y = cells_y - block_h + 1
        blocks_x = cells_x - block_w + 1
        n = blocks_y * blocks_x * block_h * block_w * orientations
    """
    h, w = int(image_shape[0]), int(image_shape[1])
    o = int(orientations)
    cy, cx = int(pixels_per_cell[1]), int(pixels_per_cell[0])
    by, bx = int(cells_per_block[1]), int(cells_per_block[0])
    if min(h, w, o, cy, cx, by, bx) <= 0:
        raise ValueError("HOG parameters and image_shape must be positive.")
    if h % cy != 0 or w % cx != 0:
        # skimage still computes on full cells; enforce divisibility for a stable contract.
        raise ValueError(
            f"Image shape {image_shape!r} must be divisible by pixels_per_cell {pixels_per_cell!r} "
            f"(width,height)/(cell_w,cell_h) with no remainder."
        )
    cells_y = h // cy
    cells_x = w // cx
    blocks_y = cells_y - by + 1
    blocks_x = cells_x - bx + 1
    if blocks_y <= 0 or blocks_x <= 0:
        raise ValueError(
            f"cells_per_block {cells_per_block!r} is too large for image/cell grid "
            f"({cells_y}x{cells_x} cells)."
        )
    return int(blocks_y * blocks_x * by * bx * o)




def extract_lbp_features(
    image: np.ndarray,
    resize_to: tuple[int, int] = (32, 64),
    num_points: int = 24,
    radius: int | float = 3,
    method: str = "uniform",
    multiscale: tuple[tuple[int, int | float], ...] | list[tuple[int, int | float]] | None = None,
) -> np.ndarray:
    """Extract LBP histogram features from a character image.

    The image is ALWAYS normalized first via ``normalize_character_image``.

    Dependency:
        Requires ``scikit-image`` (``skimage.feature.local_binary_pattern``).
        If missing, raises ImportError with an explicit install hint.

    Parameters meaning:
        num_points (P): number of sampling neighbors around each pixel. Higher P
            captures finer angular/local pattern resolution but increases bins.
        radius (R): radius of the circular neighborhood in pixels. Higher R
            captures texture at a larger spatial scale.

    Histogram:
        L1-normalized (sum = 1.0) per configuration, float32.

    Fixed length (uniform method):
        bins = P + 2  (uniform patterns + one non-uniform bin)
        default P=24 -> 26 bins.

    Multiscale:
        If ``multiscale`` is provided (e.g. ``((8,1),(16,2),(24,3))``), one
        histogram is computed per (P,R) in the given order and concatenated in
        that same order. Default multiscale example gives 10 + 18 + 26 = 54 dims.
        When multiscale is provided, ``num_points``/``radius`` are ignored.

    Args:
        image: Character crop (2D/3D numpy array).
        resize_to: Normalization target size as ``(width, height)``.
        num_points: P for single-scale LBP.
        radius: R for single-scale LBP.
        method: LBP method passed to skimage (default ``"uniform"``).
        multiscale: Optional sequence of ``(P, R)`` pairs.

    Returns:
        np.ndarray: 1D float32 LBP histogram feature vector.

    Raises:
        ImportError: if scikit-image is not installed.
        ValueError: on invalid input/parameters.
    """
    try:
        from skimage.feature import local_binary_pattern  # type: ignore
    except Exception as exc:  # pragma: no cover
        raise ImportError(
            "extract_lbp_features requires scikit-image. Install it with "
            "'pip install scikit-image' (package provides 'skimage')."
        ) from exc

    out_w, out_h = _validate_size(resize_to)
    if not isinstance(method, str) or not method.strip():
        raise ValueError(f"method must be a non-empty string, got {method!r}.")

    configs: list[tuple[int, float]]
    if multiscale is None:
        if not isinstance(num_points, int) or isinstance(num_points, bool) or num_points <= 0:
            raise ValueError(f"num_points (P) must be an integer > 0, got {num_points!r}.")
        if not isinstance(radius, (int, float)) or isinstance(radius, bool) or float(radius) <= 0:
            raise ValueError(f"radius (R) must be a number > 0, got {radius!r}.")
        configs = [(int(num_points), float(radius))]
    else:
        if not isinstance(multiscale, (list, tuple)) or len(multiscale) == 0:
            raise ValueError("multiscale must be a non-empty sequence of (P, R) pairs.")
        configs = []
        for i, item in enumerate(multiscale):
            if not isinstance(item, (list, tuple)) or len(item) != 2:
                raise ValueError(f"multiscale[{i}] must be a (P, R) pair, got {item!r}.")
            p, r = item
            if not isinstance(p, int) or isinstance(p, bool) or p <= 0:
                raise ValueError(f"multiscale[{i}] P must be int > 0, got {p!r}.")
            if not isinstance(r, (int, float)) or isinstance(r, bool) or float(r) <= 0:
                raise ValueError(f"multiscale[{i}] R must be number > 0, got {r!r}.")
            configs.append((int(p), float(r)))

    normalized = normalize_character_image(
        image,
        size=(out_w, out_h),
        padding=2,
        keep_aspect_ratio=True,
        polarity="auto",
        binarize=False,
    )

    hists: list[np.ndarray] = []
    for p, r in configs:
        lbp = local_binary_pattern(normalized, P=p, R=r, method=method)
        # Uniform LBP gives integer codes in [0, P+1] (P+2 bins total).
        if method.strip().lower() == "uniform":
            n_bins = p + 2
            hist, _ = np.histogram(
                lbp.ravel(),
                bins=np.arange(0, n_bins + 1, dtype=np.float32),
                range=(0, n_bins),
            )
        else:
            # Generic fallback: infer bins from observed codes (deterministic for fixed input/method).
            codes = lbp.ravel().astype(np.int32)
            n_bins = int(codes.max()) + 1 if codes.size else 1
            hist, _ = np.histogram(codes, bins=np.arange(0, n_bins + 1, dtype=np.float32), range=(0, n_bins))

        hist = hist.astype(np.float32)
        total = float(hist.sum())
        if total > 0:
            hist /= total
        else:
            hist = np.zeros_like(hist, dtype=np.float32)
        hists.append(hist.astype(np.float32))

    vec = np.concatenate(hists).astype(np.float32) if hists else np.zeros((0,), dtype=np.float32)
    if not np.all(np.isfinite(vec)):
        raise ValueError("LBP feature vector contains NaN or Inf values.")
    # sanity: fixed length for uniform configs
    if method.strip().lower() == "uniform":
        expected = int(sum(p + 2 for p, _ in configs))
        if vec.shape[0] != expected:
            raise ValueError(f"LBP dimension mismatch: got {vec.shape[0]}, expected {expected}.")
        # per-hist L1 norm already 1 (or zero). No global renorm to preserve concatenation order meaning.
    return vec


# Ordered geometric feature names (fixed length = 31). Index = vector position.
# This order is STABLE and must not change (classifier matrix X depends on it).
GEOMETRIC_FEATURE_NAMES: list[str] = [
    "aspect_ratio",        # 0  width/height of normalized char bbox; separates 1/I (narrow) vs W/M (wide)
    "foreground_density",  # 1  foreground pixels / total pixels; overall ink amount
    "hole_count",          # 2  number of internal holes (contour hierarchy); 0/1/8/B/D/O/P cue
    "contour_count",       # 3  number of external contours; fragmented glyphs
    "extent",              # 4  contour area / bounding-rect area; fill ratio
    "solidity",            # 5  contour area / convex-hull area; concavities (C/G vs O)
    "hu_1",                # 6  Hu moment 1 (log-signed); global shape
    "hu_2",                # 7  Hu moment 2 (log-signed)
    "hu_3",                # 8  Hu moment 3 (log-signed)
    "hu_4",                # 9  Hu moment 4 (log-signed)
    "hu_5",                # 10 Hu moment 5 (log-signed)
    "hu_6",                # 11 Hu moment 6 (log-signed)
    "hu_7",                # 12 Hu moment 7 (log-signed); reflection/skew sensitivity
    "proj_row_1",          # 13 row projection bin 1 (top) normalized mass
    "proj_row_2",          # 14
    "proj_row_3",          # 15
    "proj_row_4",          # 16
    "proj_row_5",          # 17
    "proj_row_6",          # 18
    "proj_row_7",          # 19
    "proj_row_8",          # 20 row projection bin 8 (bottom)
    "proj_col_1",          # 21 col projection bin 1 (left) normalized mass
    "proj_col_2",          # 22
    "proj_col_3",          # 23
    "proj_col_4",          # 24
    "proj_col_5",          # 25
    "proj_col_6",          # 26
    "proj_col_7",          # 27
    "proj_col_8",          # 28 col projection bin 8 (right)
    "centroid_x",          # 29 relative centroid x in [0,1]; left/right mass balance
    "centroid_y",          # 30 relative centroid y in [0,1]; top/bottom mass balance
]

GEOMETRIC_FEATURE_DIM: int = len(GEOMETRIC_FEATURE_NAMES)  # 31


def _log_signed_hu(hu: np.ndarray) -> np.ndarray:
    """Log-transform Hu moments preserving sign: -sign(h)*log10(|h|)."""
    out = np.zeros((7,), dtype=np.float32)
    for i in range(min(7, hu.size)):
        v = float(hu[i])
        if v == 0.0 or not np.isfinite(v):
            out[i] = 0.0
        else:
            out[i] = float(-np.sign(v) * np.log10(abs(v) + 1e-30))
    return out


def _safe_normalize_hist(values: np.ndarray) -> np.ndarray:
    hist = np.asarray(values, dtype=np.float32).reshape(-1)
    s = float(hist.sum())
    if s > 0:
        hist = hist / s
    else:
        hist = np.zeros_like(hist, dtype=np.float32)
    return hist.astype(np.float32)


def extract_geometric_features(
    image: np.ndarray,
    return_dict: bool = False,
) -> np.ndarray | dict[str, float]:
    """Extract fixed-length interpretable geometric features from a character.

    The image is ALWAYS normalized with ``normalize_character_image(binarize=True)``.
    Foreground convention: character strokes = 255 (white), background = 0.

    Output contract (fixed length, stable order):
        Length = 31 (``GEOMETRIC_FEATURE_DIM``). Names/order in
        ``GEOMETRIC_FEATURE_NAMES``. This fixed order is required so the
        classifier feature matrix X has consistent columns.

    Feature groups / interpretation:
        - aspect_ratio (idx 0): width/height. Narrow chars like 1/I < wide W/M.
        - foreground_density (idx 1): ink density.
        - hole_count (idx 2): internal holes via contour hierarchy (0,8,B,D,O,P).
        - contour_count (idx 3): external contour count (fragmentation).
        - extent (idx 4), solidity (idx 5): fill/concavity shape cues.
        - hu_1..hu_7 (idx 6-12): log-signed Hu moments (scale/rotation invariant
          shape descriptors; log transform keeps dynamic range usable).
        - proj_row_1..8 (idx 13-20): 8-bin normalized row projection (top->bottom).
        - proj_col_1..8 (idx 21-28): 8-bin normalized col projection (left->right).
        - centroid_x/y (idx 29-30): relative centroid position in [0,1].

    Empty/no-foreground case:
        Returns a zero vector of the SAME length (never exception, never variable
        length) so it cannot break classifier matrix construction.

    Args:
        image: Character image (2D/3D numpy array).
        return_dict: If True, return an ordered dict (name->float) convertible to
            the same vector via ``np.array(list(d.values()), dtype=np.float32)``.

    Returns:
        np.ndarray (float32, shape (31,)) or Ordered dict when return_dict=True.
    """
    if not isinstance(return_dict, bool):
        raise ValueError(f"return_dict must be a boolean, got {type(return_dict).__name__}.")

    # Empty/invalid image -> zero vector (contract: never exception for missing content).
    try:
        normalized = normalize_character_image(
            image,
            size=(32, 64),
            padding=2,
            keep_aspect_ratio=True,
            polarity="auto",
            binarize=True,
        )
    except Exception:
        zeros = np.zeros((GEOMETRIC_FEATURE_DIM,), dtype=np.float32)
        if return_dict:
            return {name: 0.0 for name in GEOMETRIC_FEATURE_NAMES}
        return zeros

    h, w = normalized.shape[:2]
    fg = (normalized > 0).astype(np.uint8)
    fg_count = int(fg.sum())
    total = float(h * w)

    if fg_count == 0:
        zeros = np.zeros((GEOMETRIC_FEATURE_DIM,), dtype=np.float32)
        if return_dict:
            return {name: 0.0 for name in GEOMETRIC_FEATURE_NAMES}
        return zeros

    ys, xs = np.where(fg > 0)
    x0, x1 = int(xs.min()), int(xs.max())
    y0, y1 = int(ys.min()), int(ys.max())
    bw = max(1, x1 - x0 + 1)
    bh = max(1, y1 - y0 + 1)
    aspect_ratio = float(bw) / float(bh)
    foreground_density = float(fg_count) / max(total, 1.0)

    # Contours / holes
    contours, hierarchy = cv2.findContours(fg.copy(), cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE)
    contour_count = 0
    hole_count = 0
    if hierarchy is not None and len(hierarchy) > 0:
        hier = hierarchy[0]
        for i in range(len(hier)):
            parent = int(hier[i][3])
            if parent == -1:
                contour_count += 1
            else:
                hole_count += 1
    else:
        contour_count = len(contours)

    # Extent / solidity from largest external contour (fallback to bbox)
    extent = float(fg_count) / float(bw * bh)
    solidity = 0.0
    if contours:
        # largest contour by area
        c = max(contours, key=cv2.contourArea)
        area = float(cv2.contourArea(c))
        x, y, ww, hh = cv2.boundingRect(c)
        extent = float(area) / float(max(ww * hh, 1))
        hull = cv2.convexHull(c)
        hull_area = float(cv2.contourArea(hull))
        solidity = float(area) / hull_area if hull_area > 0 else 0.0
    solidity = float(np.clip(solidity, 0.0, 1.0))
    extent = float(np.clip(extent, 0.0, 1.0))

    # Hu moments (log-signed)
    moments = cv2.moments(fg, binaryImage=True)
    hu = cv2.HuMoments(moments).reshape(-1)
    hu_log = _log_signed_hu(hu)

    # Projections: 8 bins rows (top->bottom), 8 bins cols (left->right)
    row_proj = fg.sum(axis=1).astype(np.float32)  # length h
    col_proj = fg.sum(axis=0).astype(np.float32)  # length w
    row_bins = np.array([row_proj[i * h // 8:(i + 1) * h // 8].sum() for i in range(8)], dtype=np.float32)
    col_bins = np.array([col_proj[i * w // 8:(i + 1) * w // 8].sum() for i in range(8)], dtype=np.float32)
    row_hist = _safe_normalize_hist(row_bins)
    col_hist = _safe_normalize_hist(col_bins)

    # Centroid relative
    m10 = float(moments.get("m10", 0.0))
    m01 = float(moments.get("m01", 0.0))
    m00 = float(moments.get("m00", 0.0))
    if m00 > 0:
        cx = (m10 / m00) / max(float(w - 1), 1.0)
        cy = (m01 / m00) / max(float(h - 1), 1.0)
    else:
        cx, cy = 0.5, 0.5

    values = [
        aspect_ratio,
        foreground_density,
        float(hole_count),
        float(contour_count),
        extent,
        solidity,
        *[float(v) for v in hu_log],
        *[float(v) for v in row_hist],
        *[float(v) for v in col_hist],
        float(np.clip(cx, 0.0, 1.0)),
        float(np.clip(cy, 0.0, 1.0)),
    ]

    vec = np.asarray(values, dtype=np.float32).reshape(-1)
    if vec.shape[0] != GEOMETRIC_FEATURE_DIM:
        raise RuntimeError(
            f"Geometric feature length mismatch: got {vec.shape[0]}, expected {GEOMETRIC_FEATURE_DIM}."
        )
    if not np.all(np.isfinite(vec)):
        vec = np.nan_to_num(vec, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)

    if return_dict:
        return {name: float(vec[i]) for i, name in enumerate(GEOMETRIC_FEATURE_NAMES)}
    return vec

def extract_hog_features(
    image: np.ndarray,
    resize_to: tuple[int, int] = (32, 64),
    orientations: int = 9,
    pixels_per_cell: tuple[int, int] = (8, 8),
    cells_per_block: tuple[int, int] = (2, 2),
    block_norm: str = "L2-Hys",
    visualize: bool = False,
):
    """Extract HOG features from a character image.

    The image is ALWAYS normalized first via ``normalize_character_image`` with
    ``size=resize_to`` (size convention: ``(width, height)``).

    Dependency:
        Requires ``scikit-image`` (``skimage.feature.hog``). If missing, raises
        ImportError with an explicit install hint.

    Default dimension (contract):
        resize_to=(32,64) [W,H], pixels_per_cell=(8,8), cells_per_block=(2,2),
        orientations=9 -> cells=4x8, blocks=3x7, features = 3*7*2*2*9 = 756.

    Args:
        image: Character crop (2D/3D numpy array).
        resize_to: Normalization target size as ``(width, height)``.
        orientations: Number of gradient orientation bins.
        pixels_per_cell: Cell size as ``(width, height)`` in pixels.
        cells_per_block: Block size in cells as ``(width, height)`` in cells.
        block_norm: Block normalization method passed to skimage.
        visualize: If True, also return skimage HOG visualization image.

    Returns:
        np.ndarray | tuple[np.ndarray, np.ndarray]:
            1D float32 feature vector; or (vector, hog_image) when visualize=True.

    Raises:
        ImportError: if scikit-image is not installed.
        ValueError: on invalid input/parameters or dimension mismatch.
    """
    try:
        from skimage.feature import hog  # type: ignore
    except Exception as exc:  # pragma: no cover - depends on environment
        raise ImportError(
            "extract_hog_features requires scikit-image. Install it with "
            "'pip install scikit-image' (package provides 'skimage')."
        ) from exc

    out_w, out_h = _validate_size(resize_to)
    if not isinstance(orientations, int) or isinstance(orientations, bool) or orientations < 1:
        raise ValueError(f"orientations must be an integer >= 1, got {orientations!r}.")
    if (
        not isinstance(pixels_per_cell, (tuple, list)) or len(pixels_per_cell) != 2
        or not all(isinstance(v, int) and not isinstance(v, bool) and v > 0 for v in pixels_per_cell)
    ):
        raise ValueError("pixels_per_cell must be a pair of positive integers (width, height).")
    if (
        not isinstance(cells_per_block, (tuple, list)) or len(cells_per_block) != 2
        or not all(isinstance(v, int) and not isinstance(v, bool) and v > 0 for v in cells_per_block)
    ):
        raise ValueError("cells_per_block must be a pair of positive integers (width, height) in cells.")
    if not isinstance(block_norm, str) or not block_norm:
        raise ValueError(f"block_norm must be a non-empty string, got {block_norm!r}.")
    if not isinstance(visualize, bool):
        raise ValueError(f"visualize must be a boolean, got {type(visualize).__name__}.")

    normalized = normalize_character_image(
        image,
        size=(out_w, out_h),
        padding=2,
        keep_aspect_ratio=True,
        polarity="auto",
        binarize=False,
    )

    # HOG expects (row, col) = (height, width); pixels_per_cell/cells_per_block in skimage are also (row,col).
    ppc = (int(pixels_per_cell[1]), int(pixels_per_cell[0]))
    cpb = (int(cells_per_block[1]), int(cells_per_block[0]))
    expected = _expected_hog_feature_size((out_h, out_w), orientations, (pixels_per_cell[0], pixels_per_cell[1]), (cells_per_block[0], cells_per_block[1]))

    hog_kwargs = dict(
        orientations=orientations,
        pixels_per_cell=ppc,
        cells_per_block=cpb,
        block_norm=block_norm,
        transform_sqrt=True,
        feature_vector=True,
    )

    if visualize:
        features, hog_image = hog(normalized, visualize=True, **hog_kwargs)
    else:
        features = hog(normalized, visualize=False, **hog_kwargs)
        hog_image = None

    vec = np.asarray(features, dtype=np.float32).reshape(-1)
    if vec.shape[0] != expected:
        raise ValueError(
            f"HOG feature dimension mismatch: got {vec.shape[0]}, expected {expected} "
            f"for size={resize_to!r}, orientations={orientations}, pixels_per_cell={pixels_per_cell!r}, "
            f"cells_per_block={cells_per_block!r}."
        )
    if not np.all(np.isfinite(vec)):
        raise ValueError("HOG feature vector contains NaN or Inf values.")

    if visualize:
        if hog_image is None:
            raise RuntimeError("HOG visualization requested but no image was returned.")
        hog_image = np.asarray(hog_image)
        return vec, hog_image
    return vec
