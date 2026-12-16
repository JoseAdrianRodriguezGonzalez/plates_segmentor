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




def _lbp_uniform_fallback(image: np.ndarray, p: int, r: float) -> np.ndarray:
    """Deterministic uniform LBP fallback (numpy). Codes 0..P uniform, P+1 non-uniform."""
    img = np.asarray(image, dtype=np.float32)
    h, w = img.shape[:2]
    angles = -2 * np.pi * np.arange(p, dtype=np.float32) / float(p)
    dy = -r * np.sin(angles)
    dx = r * np.cos(angles)
    yy, xx = np.meshgrid(np.arange(h, dtype=np.float32), np.arange(w, dtype=np.float32), indexing='ij')
    codes = np.zeros((h, w), dtype=np.int32)
    bits = np.zeros((h, w, p), dtype=np.uint8)
    for i in range(p):
        ys = yy + dy[i]
        xs = xx + dx[i]
        y0 = np.floor(ys).astype(np.int32); x0 = np.floor(xs).astype(np.int32)
        y1 = y0 + 1; x1 = x0 + 1
        wy = ys - y0; wx = xs - x0
        y0c = np.clip(y0, 0, h - 1); y1c = np.clip(y1, 0, h - 1)
        x0c = np.clip(x0, 0, w - 1); x1c = np.clip(x1, 0, w - 1)
        v = (
            (1 - wy) * (1 - wx) * img[y0c, x0c]
            + (1 - wy) * (wx) * img[y0c, x1c]
            + (wy) * (1 - wx) * img[y1c, x0c]
            + (wy) * (wx) * img[y1c, x1c]
        )
        bits[..., i] = (v >= img).astype(np.uint8)
    transitions = np.sum(np.abs(bits - np.roll(bits, shift=-1, axis=2)), axis=2)
    ones = np.sum(bits, axis=2)
    uniform = transitions <= 2
    codes = np.where(uniform, ones, p + 1).astype(np.int32)
    return codes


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
    Backend: uses skimage when available; else deterministic numpy fallback for
    method='uniform' with SAME dim contract (P+2 bins per config). Loud warning.
    P=num_points (angular resolution), R=radius (texture scale).
    Histogram L1-normalized (sum=1) per config, float32.
    Uniform length: P+2 (default P=24 -> 26). Multiscale concatenated in order,
    e.g. ((8,1),(16,2),(24,3)) -> 10+18+26=54.
    """
    out_w, out_h = _validate_size(resize_to)
    if not isinstance(method, str) or not method.strip():
        raise ValueError(f"method must be a non-empty string, got {method!r}.")

    configs: list[tuple[int, float]] = []
    if multiscale is None:
        if not isinstance(num_points, int) or isinstance(num_points, bool) or num_points <= 0:
            raise ValueError(f"num_points (P) must be an integer > 0, got {num_points!r}.")
        if not isinstance(radius, (int, float)) or isinstance(radius, bool) or float(radius) <= 0:
            raise ValueError(f"radius (R) must be a number > 0, got {radius!r}.")
        configs = [(int(num_points), float(radius))]
    else:
        if not isinstance(multiscale, (list, tuple)) or len(multiscale) == 0:
            raise ValueError("multiscale must be a non-empty sequence of (P, R) pairs.")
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

    method_l = method.strip().lower()
    use_skimage = False
    lbp_fn = None
    try:
        from skimage.feature import local_binary_pattern as _lbp  # type: ignore
        lbp_fn = _lbp
        use_skimage = True
    except Exception:
        if method_l != "uniform":
            raise ImportError("LBP fallback supports only method='uniform' when skimage is missing.")
        import warnings
        warnings.warn("skimage not available; using deterministic numpy uniform-LBP fallback (same dim contract).", RuntimeWarning, stacklevel=2)

    hists: list[np.ndarray] = []
    for p, r in configs:
        lbp = lbp_fn(normalized, P=p, R=r, method=method) if (use_skimage and lbp_fn is not None) else _lbp_uniform_fallback(normalized, p=p, r=float(r))
        if method_l == "uniform":
            n_bins = p + 2
            hist, _ = np.histogram(lbp.ravel(), bins=np.arange(0, n_bins + 1, dtype=np.float32), range=(0, n_bins))
        else:
            codes = lbp.ravel().astype(np.int32)
            n_bins = int(codes.max()) + 1 if codes.size else 1
            hist, _ = np.histogram(codes, bins=np.arange(0, n_bins + 1, dtype=np.float32), range=(0, n_bins))
        hist = hist.astype(np.float32)
        total = float(hist.sum())
        hist = hist / total if total > 0 else np.zeros_like(hist, dtype=np.float32)
        hists.append(hist.astype(np.float32))

    vec = np.concatenate(hists).astype(np.float32) if hists else np.zeros((0,), dtype=np.float32)
    if not np.all(np.isfinite(vec)):
        raise ValueError("LBP feature vector contains NaN or Inf values.")
    if method_l == "uniform":
        expected = int(sum(p + 2 for p, _ in configs))
        if vec.shape[0] != expected:
            raise ValueError(f"LBP dimension mismatch: got {vec.shape[0]}, expected {expected}.")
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

def _hog_fallback(
    normalized: np.ndarray,
    *,
    orientations: int,
    pixels_per_cell: tuple[int, int],  # (width,height)
    cells_per_block: tuple[int, int],  # (width,height) in cells
    block_norm: str,
) -> np.ndarray:
    """Deterministic numpy/OpenCV HOG fallback (same dim contract as skimage defaults).

    Uses simple gradients, unsigned orientation bins in [0,180), bilinear-like
    interpolation between adjacent bins, and L2-Hys block normalization.
    """
    img = np.asarray(normalized, dtype=np.float32)
    h, w = img.shape[:2]
    cell_w, cell_h = int(pixels_per_cell[0]), int(pixels_per_cell[1])
    block_w, block_h = int(cells_per_block[0]), int(cells_per_block[1])
    n_cells_x = w // cell_w
    n_cells_y = h // cell_h

    # Gradients (same simple kernel as common HOG impl)
    gx = np.zeros_like(img)
    gy = np.zeros_like(img)
    gx[:, 1:-1] = img[:, 2:] - img[:, :-2]
    gx[:, 0] = img[:, 1] - img[:, 0]
    gx[:, -1] = img[:, -1] - img[:, -2]
    gy[1:-1, :] = img[2:, :] - img[:-2, :]
    gy[0, :] = img[1, :] - img[0, :]
    gy[-1, :] = img[-1, :] - img[-2, :]
    mag = np.sqrt(gx * gx + gy * gy)
    ang = (np.rad2deg(np.arctan2(gy, gx)) % 180.0).astype(np.float32)

    # Cell histograms
    cell_hist = np.zeros((n_cells_y, n_cells_x, orientations), dtype=np.float32)
    bin_size = 180.0 / float(orientations)
    for y in range(n_cells_y):
        y0 = y * cell_h
        y1 = y0 + cell_h
        for x in range(n_cells_x):
            x0 = x * cell_w
            x1 = x0 + cell_w
            a = ang[y0:y1, x0:x1].reshape(-1)
            m = mag[y0:y1, x0:x1].reshape(-1)
            if a.size == 0:
                continue
            bin_pos = a / bin_size - 0.5
            b0 = np.floor(bin_pos).astype(np.int32)
            b1 = b0 + 1
            w1 = bin_pos - b0
            w0 = 1.0 - w1
            b0 = b0 % orientations
            b1 = b1 % orientations
            # accumulate
            for bi, wi in ((b0, w0), (b1, w1)):
                np.add.at(cell_hist[y, x], bi, (m * wi).astype(np.float32))

    # Blocks
    n_blocks_y = n_cells_y - block_h + 1
    n_blocks_x = n_cells_x - block_w + 1
    eps = 1e-5
    blocks = []
    for by in range(n_blocks_y):
        for bx in range(n_blocks_x):
            block = cell_hist[by:by + block_h, bx:bx + block_w, :].reshape(-1).astype(np.float32)
            if str(block_norm).upper() in {"L2-HYS", "L2HYS"}:
                norm = np.sqrt(np.sum(block * block) + eps * eps)
                block = block / norm
                block = np.clip(block, 0.2, None)
                norm = np.sqrt(np.sum(block * block) + eps * eps)
                block = block / norm
            else:
                norm = np.sqrt(np.sum(block * block) + eps * eps)
                block = block / norm
            blocks.append(block)
    if not blocks:
        return np.zeros((0,), dtype=np.float32)
    return np.concatenate(blocks).astype(np.float32)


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

    Dependency/Backend:
        Uses ``skimage.feature.hog`` when available. If scikit-image is not
        installed, falls back to a deterministic numpy/OpenCV implementation
        with the SAME dimension contract (and logs a loud warning). This avoids
        silent degradation to geometry-only features.

    Default dimension (contract):
        resize_to=(32,64) [W,H], pixels_per_cell=(8,8), cells_per_block=(2,2),
        orientations=9 -> cells=4x8, blocks=3x7, features = 3*7*2*2*9 = 756.

    Returns:
        np.ndarray | tuple[np.ndarray, np.ndarray]:
            1D float32 feature vector; or (vector, hog_image) when visualize=True.
    """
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

    expected = _expected_hog_feature_size((out_h, out_w), orientations, (pixels_per_cell[0], pixels_per_cell[1]), (cells_per_block[0], cells_per_block[1]))

    hog_image = None
    used_skimage = False
    try:
        from skimage.feature import hog  # type: ignore
        ppc = (int(pixels_per_cell[1]), int(pixels_per_cell[0]))
        cpb = (int(cells_per_block[1]), int(cells_per_block[0]))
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
        used_skimage = True
        vec = np.asarray(features, dtype=np.float32).reshape(-1)
    except Exception:
        # Deterministic fallback (no silent degradation to geometric-only).
        import warnings
        warnings.warn(
            "skimage not available; using deterministic numpy HOG fallback (same dim contract).",
            RuntimeWarning,
            stacklevel=2,
        )
        vec = _hog_fallback(
            normalized,
            orientations=orientations,
            pixels_per_cell=(int(pixels_per_cell[0]), int(pixels_per_cell[1])),
            cells_per_block=(int(cells_per_block[0]), int(cells_per_block[1])),
            block_norm=block_norm,
        )
        if visualize:
            # Simple magnitude visualization fallback.
            gx = cv2.Sobel(normalized, cv2.CV_32F, 1, 0, ksize=1)
            gy = cv2.Sobel(normalized, cv2.CV_32F, 0, 1, ksize=1)
            hog_image = cv2.magnitude(gx, gy)

    vec = np.asarray(vec, dtype=np.float32).reshape(-1)
    if vec.shape[0] != expected:
        raise ValueError(
            f"HOG feature dimension mismatch: got {vec.shape[0]}, expected {expected} "
            f"for size={resize_to!r}, orientations={orientations}, pixels_per_cell={pixels_per_cell!r}, "
            f"cells_per_block={cells_per_block!r}. (backend={'skimage' if used_skimage else 'fallback'})"
        )
    if not np.all(np.isfinite(vec)):
        raise ValueError("HOG feature vector contains NaN or Inf values.")

    if visualize:
        if hog_image is None:
            hog_image = np.zeros_like(normalized, dtype=np.float32)
        return vec, np.asarray(hog_image)
    return vec

# ---------------------------------------------------------------------------
# Phase 4: ML feature composition / classifier / reconstruction / integration
# ---------------------------------------------------------------------------

from typing import Any, Sequence
import json
import os


DEFAULT_FEATURE_TYPES: tuple[str, ...] = ("hog", "lbp", "geometric")
DEFAULT_NORMALIZE_CONFIG: dict[str, Any] = {
    "size": (32, 64),  # (width, height)
    "padding": 2,
    "keep_aspect_ratio": True,
    "polarity": "auto",
    "binarize": False,
}


def _normalize_feature_types(feature_types: Sequence[str]) -> tuple[str, ...]:
    if not isinstance(feature_types, (list, tuple)) or len(feature_types) == 0:
        raise ValueError("feature_types must be a non-empty sequence of feature names.")
    out: list[str] = []
    valid = {"hog", "lbp", "geometric"}
    for ft in feature_types:
        if not isinstance(ft, str):
            raise ValueError(f"feature type must be string, got {type(ft).__name__}.")
        name = ft.strip().lower()
        if name not in valid:
            raise ValueError(f"Unsupported feature type {ft!r}. Supported: {sorted(valid)}")
        if name in out:
            raise ValueError(f"Duplicate feature type {ft!r}. feature_types must be unique.")
        out.append(name)
    return tuple(out)


def _feature_config_for(feature_types: Sequence[str], feature_config: dict[str, Any] | None) -> dict[str, dict[str, Any]]:
    cfg = feature_config or {}
    if not isinstance(cfg, dict):
        raise ValueError(f"feature_config must be a dict or None, got {type(cfg).__name__}.")
    resolved: dict[str, dict[str, Any]] = {}
    for ft in _normalize_feature_types(feature_types):
        raw = cfg.get(ft, {})
        if raw is None:
            raw = {}
        if not isinstance(raw, dict):
            raise ValueError(f"feature_config['{ft}'] must be a dict, got {type(raw).__name__}.")
        resolved[ft] = dict(raw)
    # normalization config is shared (not concatenated as feature block)
    norm_raw = cfg.get("normalize", {})
    if norm_raw is None:
        norm_raw = {}
    if not isinstance(norm_raw, dict):
        raise ValueError(f"feature_config['normalize'] must be a dict, got {type(norm_raw).__name__}.")
    norm = dict(DEFAULT_NORMALIZE_CONFIG)
    norm.update(norm_raw)
    norm["size"] = _validate_size(tuple(norm.get("size", (32, 64))))
    resolved["normalize"] = norm
    return resolved


def feature_vector_size(
    feature_types: Sequence[str] = DEFAULT_FEATURE_TYPES,
    feature_config: dict[str, Any] | None = None,
) -> int:
    """Return fixed feature-vector dimension for a feature configuration.

    Stable order is the same as ``feature_types`` (default: hog, lbp, geometric).
    """
    fts = _normalize_feature_types(feature_types)
    cfg = _feature_config_for(fts, feature_config)
    norm = cfg["normalize"]
    size = _validate_size(tuple(norm.get("size", (32, 64))))
    total = 0
    for ft in fts:
        c = cfg[ft]
        if ft == "hog":
            orientations = int(c.get("orientations", 9))
            pixels_per_cell = tuple(c.get("pixels_per_cell", (8, 8)))
            cells_per_block = tuple(c.get("cells_per_block", (2, 2)))
            total += _expected_hog_feature_size((int(size[1]), int(size[0])), orientations, (int(pixels_per_cell[0]), int(pixels_per_cell[1])), (int(cells_per_block[0]), int(cells_per_block[1])))
        elif ft == "lbp":
            method = str(c.get("method", "uniform")).strip().lower()
            multiscale = c.get("multiscale", None)
            if multiscale is None:
                p = int(c.get("num_points", 24))
                if method == "uniform":
                    total += p + 2
                else:
                    # Unknown for non-uniform without image; require explicit n_bins.
                    n_bins = c.get("n_bins")
                    if n_bins is None:
                        raise ValueError("feature_vector_size for non-uniform LBP requires feature_config['lbp']['n_bins'].")
                    total += int(n_bins)
            else:
                for item in multiscale:
                    p = int(item[0])
                    if method == "uniform":
                        total += p + 2
                    else:
                        raise ValueError("feature_vector_size for multiscale non-uniform LBP is not supported; use uniform method.")
        elif ft == "geometric":
            total += GEOMETRIC_FEATURE_DIM
        else:
            raise ValueError(f"Unsupported feature type {ft!r}.")
    return int(total)


def build_feature_vector(
    image: np.ndarray,
    feature_types: Sequence[str] = DEFAULT_FEATURE_TYPES,
    feature_config: dict[str, Any] | None = None,
) -> np.ndarray:
    """Build a fixed-length feature vector for one character image.

    The vector is a concatenation in the SAME order as ``feature_types``.
    Default stable order: ``("hog", "lbp", "geometric")``.

    feature_config keys (optional):
        - "normalize": {size, padding, keep_aspect_ratio, polarity, binarize}
          (size is (width,height); used by HOG/LBP normalization path)
        - "hog": {resize_to/size, orientations, pixels_per_cell, cells_per_block, block_norm, visualize}
        - "lbp": {resize_to/size, num_points, radius, method, multiscale}
        - "geometric": {}

    Returns:
        np.ndarray: 1D float32 finite vector with fixed dimension.
    """
    fts = _normalize_feature_types(feature_types)
    cfg = _feature_config_for(fts, feature_config)
    norm = cfg["normalize"]
    size = _validate_size(tuple(norm.get("size", (32, 64))))

    chunks: list[np.ndarray] = []
    for ft in fts:
        c = cfg[ft]
        if ft == "hog":
            vec = extract_hog_features(
                image,
                resize_to=tuple(c.get("resize_to", c.get("size", size))),
                orientations=int(c.get("orientations", 9)),
                pixels_per_cell=tuple(c.get("pixels_per_cell", (8, 8))),
                cells_per_block=tuple(c.get("cells_per_block", (2, 2))),
                block_norm=str(c.get("block_norm", "L2-Hys")),
                visualize=False,
            )
            chunks.append(np.asarray(vec, dtype=np.float32).reshape(-1))
        elif ft == "lbp":
            vec = extract_lbp_features(
                image,
                resize_to=tuple(c.get("resize_to", c.get("size", size))),
                num_points=int(c.get("num_points", 24)),
                radius=float(c.get("radius", 3)),
                method=str(c.get("method", "uniform")),
                multiscale=c.get("multiscale", None),
            )
            chunks.append(np.asarray(vec, dtype=np.float32).reshape(-1))
        elif ft == "geometric":
            # geometric uses its own normalization contract (32x64 binarized) internally.
            vec = extract_geometric_features(image, return_dict=False)
            chunks.append(np.asarray(vec, dtype=np.float32).reshape(-1))

    out = np.concatenate(chunks).astype(np.float32) if chunks else np.zeros((0,), dtype=np.float32)
    expected = feature_vector_size(fts, cfg)
    if out.shape[0] != expected:
        raise ValueError(f"Feature vector length mismatch: got {out.shape[0]}, expected {expected}.")
    if not np.all(np.isfinite(out)):
        raise ValueError("Feature vector contains NaN or Inf values.")
    return out

def _validate_training_data(X: np.ndarray, y: Sequence[str]) -> tuple[np.ndarray, np.ndarray]:
    if not isinstance(X, np.ndarray):
        raise ValueError(f"X must be a numpy.ndarray, got {type(X).__name__}.")
    if X.ndim != 2:
        raise ValueError(f"X must be a 2D array (n_samples, n_features), got shape {X.shape!r}.")
    if X.shape[0] < 2:
        raise ValueError("X must contain at least 2 samples.")
    if X.shape[1] < 1:
        raise ValueError("X must contain at least 1 feature.")
    if not np.all(np.isfinite(X)):
        raise ValueError("X contains NaN or Inf values.")
    X = np.asarray(X, dtype=np.float32)

    if not isinstance(y, (list, tuple, np.ndarray)):
        raise ValueError(f"y must be a sequence of labels, got {type(y).__name__}.")
    y_arr = np.asarray(list(y), dtype=object).reshape(-1)
    if y_arr.shape[0] != X.shape[0]:
        raise ValueError(f"X and y must have same number of samples: {X.shape[0]} != {y_arr.shape[0]}.")
    labels: list[str] = []
    for i, label in enumerate(y_arr.tolist()):
        if not isinstance(label, str) or len(label) != 1:
            raise ValueError(
                f"Each y label must be a single-character string; got {label!r} at index {i}."
            )
        labels.append(label)
    y_out = np.asarray(labels, dtype=object)
    if len(np.unique(y_out)) < 2:
        raise ValueError("y must contain at least 2 classes to train a classifier.")
    return X, y_out


def train_character_classifier(
    X: np.ndarray,
    y: Sequence[str],
    model_type: str = "svm",
    random_state: int = 42,
    **kwargs,
):
    """Train a character classifier as a sklearn Pipeline.

    IMPORTANT (leakage prevention): the StandardScaler is inside the returned
    Pipeline. The caller must pass ONLY training data (X,y) from the train split.
    Do NOT fit/scale using validation/test data.

    Args:
        X: Feature matrix (n_samples, n_features), float32/finite.
        y: Labels (n_samples,), each a single-character string.
        model_type: "svm" (RBF SVC), "knn", or "random_forest".
        random_state: Deterministic seed where applicable.
        **kwargs: Optional classifier params:
            svm: C, gamma, class_weight, probability
            knn: n_neighbors, weights, metric
            random_forest: n_estimators, max_depth, class_weight, min_samples_leaf

    Returns:
        sklearn.pipeline.Pipeline: fitted pipeline (StandardScaler + classifier).

    Raises:
        ImportError: if scikit-learn is not installed.
        ValueError: on invalid input.
    """
    try:
        from sklearn.pipeline import Pipeline
        from sklearn.preprocessing import StandardScaler
        from sklearn.svm import SVC
        from sklearn.neighbors import KNeighborsClassifier
        from sklearn.ensemble import RandomForestClassifier
    except Exception as exc:  # pragma: no cover
        raise ImportError(
            "train_character_classifier requires scikit-learn. Install it with "
            "'pip install scikit-learn'."
        ) from exc

    X_train, y_train = _validate_training_data(X, y)
    if not isinstance(model_type, str):
        raise ValueError(f"model_type must be a string, got {type(model_type).__name__}.")
    mt = model_type.strip().lower()
    if not isinstance(random_state, int) or isinstance(random_state, bool):
        raise ValueError(f"random_state must be an integer, got {random_state!r}.")

    if mt in {"svm", "svc"}:
        svm_params = {
            "kernel": "rbf",
            "C": float(kwargs.pop("C", 1.0)),
            "gamma": kwargs.pop("gamma", "scale"),
            "probability": bool(kwargs.pop("probability", True)),
            "class_weight": kwargs.pop("class_weight", None),
            "random_state": random_state,
        }
        if kwargs:
            raise ValueError(f"Unsupported SVM kwargs: {sorted(kwargs.keys())}")
        classifier = SVC(**svm_params)
        model_name = "svm"
    elif mt in {"knn", "kNN".lower()}:
        knn_params = {
            "n_neighbors": int(kwargs.pop("n_neighbors", 5)),
            "weights": kwargs.pop("weights", "distance"),
            "metric": kwargs.pop("metric", "minkowski"),
        }
        if kwargs:
            raise ValueError(f"Unsupported KNN kwargs: {sorted(kwargs.keys())}")
        classifier = KNeighborsClassifier(**knn_params)
        model_name = "knn"
    elif mt in {"random_forest", "rf"}:
        rf_params = {
            "n_estimators": int(kwargs.pop("n_estimators", 200)),
            "max_depth": kwargs.pop("max_depth", None),
            "class_weight": kwargs.pop("class_weight", None),
            "min_samples_leaf": int(kwargs.pop("min_samples_leaf", 1)),
            "random_state": random_state,
            "n_jobs": int(kwargs.pop("n_jobs", 1)),
        }
        if kwargs:
            raise ValueError(f"Unsupported RandomForest kwargs: {sorted(kwargs.keys())}")
        classifier = RandomForestClassifier(**rf_params)
        model_name = "random_forest"
    else:
        raise ValueError("model_type must be one of: 'svm', 'knn', 'random_forest'.")

    pipeline = Pipeline([
        ("scaler", StandardScaler()),
        ("classifier", classifier),
    ])
    pipeline.fit(X_train, y_train)
    # attach minimal attrs for introspection (pipeline still source of truth)
    pipeline._plate_model_type = model_name  # type: ignore[attr-defined]
    pipeline._plate_input_dim = int(X_train.shape[1])  # type: ignore[attr-defined]
    return pipeline


def _require_fitted_model(model: Any) -> Any:
    # sklearn fitted estimators usually expose classes_ or n_features_in_
    if model is None:
        raise ValueError("model is None; provide a trained model.")
    if not hasattr(model, "predict"):
        raise ValueError("model must have a predict() method (expected sklearn Pipeline/estimator).")
    if not hasattr(model, "classes_") and not hasattr(model, "named_steps"):
        # may still be fitted; defer to predict_proba/predict errors
        pass
    return model


def _get_model_classes(model: Any) -> list[str]:
    classes = getattr(model, "classes_", None)
    if classes is None and hasattr(model, "named_steps"):
        clf = model.named_steps.get("classifier")
        classes = getattr(clf, "classes_", None)
    if classes is None:
        raise ValueError("Model does not expose classes_. Is the model trained?")
    return [str(c) for c in list(classes)]


def predict_character(
    model: Any,
    image: np.ndarray,
    feature_types: Sequence[str] = DEFAULT_FEATURE_TYPES,
    feature_config: dict[str, Any] | None = None,
) -> tuple[str, float]:
    """Predict one character image using a trained pipeline.

    Returns:
        (label, confidence): confidence is predict_proba max.

    Raises:
        ValueError: if model is not trained/compatible or features invalid.
    """
    if isinstance(model, dict) and "model" in model:
        metadata = model.get("metadata") or {}
        if feature_config is None and isinstance(metadata.get("feature_config"), dict):
            feature_config = metadata["feature_config"]
        if feature_types == DEFAULT_FEATURE_TYPES and metadata.get("feature_types"):
            feature_types = tuple(metadata["feature_types"])
        model = model["model"]
    model = _require_fitted_model(model)
    vec = build_feature_vector(image, feature_types=feature_types, feature_config=feature_config)
    X = vec.reshape(1, -1).astype(np.float32)

    if hasattr(model, "predict_proba"):
        try:
            probas = model.predict_proba(X)[0]
        except Exception as exc:
            raise ValueError(f"Model prediction failed (predict_proba). Check feature dimension/config: {exc}") from exc
        classes = _get_model_classes(model)
        idx = int(np.argmax(probas))
        return str(classes[idx]), float(probas[idx])

    # fallback (should not happen for default models)
    try:
        pred = model.predict(X)[0]
    except Exception as exc:
        raise ValueError(f"Model prediction failed. Check feature dimension/config: {exc}") from exc
    return str(pred), 1.0

def save_model(path: str, model: Any, metadata: dict[str, Any] | None = None) -> str:
    """Persist a trained model pipeline + metadata with joblib.

    The saved artifact contains the COMPLETE sklearn Pipeline (including the
    StandardScaler) and metadata needed to reproduce inference safely:
    classes, feature_types/config, normalization config, input dimension, and
    library versions. This prevents train/inference mismatch bugs.

    Args:
        path: Destination file path (caller-controlled; no hardcoded paths).
        model: Trained sklearn Pipeline/model.
        metadata: Extra metadata dict (merged/validated).

    Returns:
        The saved path as string.
    """
    try:
        import joblib  # type: ignore
    except Exception as exc:  # pragma: no cover
        raise ImportError(
            "save_model requires joblib. Install it with 'pip install joblib' "
            "(usually installed with scikit-learn)."
        ) from exc

    if not isinstance(path, str) or not path.strip():
        raise ValueError(f"path must be a non-empty string, got {path!r}.")
    model = _require_fitted_model(model)
    if metadata is None:
        metadata = {}
    if not isinstance(metadata, dict):
        raise ValueError(f"metadata must be a dict or None, got {type(metadata).__name__}.")

    # Best-effort versions (do not fail if unavailable).
    versions: dict[str, str] = {}
    for mod_name in ("numpy", "cv2", "sklearn", "joblib", "skimage"):
        try:
            mod = __import__(mod_name)
            ver = getattr(mod, "__version__", None)
            if ver:
                versions[mod_name] = str(ver)
        except Exception:
            continue

    classes = None
    try:
        classes = _get_model_classes(model)
    except Exception:
        classes = None

    artifact = {
        "format": "plates_segmentor.character_model.v1",
        "model": model,
        "metadata": {
            **metadata,
            "classes": classes,
            "sklearn_classes_": classes,
            "input_dim": getattr(model, "_plate_input_dim", metadata.get("input_dim")),
            "versions": {**versions, **(metadata.get("versions") or {})},
        },
    }
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    joblib.dump(artifact, path)
    return path


def load_model(path: str) -> dict[str, Any]:
    """Load a model artifact saved by ``save_model``.

    Returns:
        dict with keys: "model" (pipeline) and "metadata" (dict).

    Raises:
        ImportError: if joblib missing.
        ValueError: on invalid path/artifact.
    """
    try:
        import joblib  # type: ignore
    except Exception as exc:  # pragma: no cover
        raise ImportError(
            "load_model requires joblib. Install it with 'pip install joblib' "
            "(usually installed with scikit-learn)."
        ) from exc
    if not isinstance(path, str) or not path.strip():
        raise ValueError(f"path must be a non-empty string, got {path!r}.")
    if not os.path.exists(path):
        raise ValueError(f"Model file not found: {path}")

    artifact = joblib.load(path)
    if isinstance(artifact, dict) and "model" in artifact:
        model = artifact["model"]
        metadata = artifact.get("metadata", {}) or {}
        if not isinstance(metadata, dict):
            metadata = {"_metadata": metadata}
        return {"model": model, "metadata": metadata}
    # Backward/simple case: raw model object
    return {"model": artifact, "metadata": {}}


def _predict_probas(model: Any, X: np.ndarray) -> tuple[list[str], np.ndarray]:
    model = _require_fitted_model(model)
    classes = _get_model_classes(model)
    if hasattr(model, "predict_proba"):
        probas = model.predict_proba(X)
        probas = np.asarray(probas, dtype=np.float32)
        if probas.ndim != 2 or probas.shape[1] != len(classes):
            raise ValueError("Model predict_proba output shape does not match classes_.")
        return classes, probas
    # fallback: one-hot from predict
    preds = model.predict(X)
    probas = np.zeros((len(preds), len(classes)), dtype=np.float32)
    class_to_idx = {c: i for i, c in enumerate(classes)}
    for i, p in enumerate(preds):
        j = class_to_idx.get(str(p))
        if j is not None:
            probas[i, j] = 1.0
    return classes, probas


def _topk_predictions(classes: list[str], probs: np.ndarray, k: int = 3) -> list[dict[str, Any]]:
    idx = np.argsort(probs)[::-1][: max(0, int(k))]
    return [{"label": str(classes[i]), "confidence": float(probs[i])} for i in idx]


def _format_class_sets(plate_format: str) -> list[set[str]]:
    if not isinstance(plate_format, str) or not plate_format:
        raise ValueError("plate_format must be a non-empty string when provided.")
    # Minimal generic tokens; caller can pass a custom format string where each
    # char is a token: 'D'=digit, 'L'=letter, 'A'=alnum, '*'=any.
    digits = set("0123456789")
    letters = set("ABCDEFGHIJKLMNOPQRSTUVWXYZ")
    alnum = digits | letters
    sets: list[set[str]] = []
    for ch in plate_format:
        if ch == "D":
            sets.append(digits)
        elif ch == "L":
            sets.append(letters)
        elif ch == "A":
            sets.append(alnum)
        elif ch == "*":
            sets.append(set())  # empty means "any"
        else:
            # Literal character constraint.
            sets.append({ch.upper()})
    return sets


def reconstruct_plate_text(
    predictions: Sequence[str],
    confidences: Sequence[float] | None = None,
    min_confidence: float = 0.0,
    unknown_char: str = "?",
    plate_format: str | None = None,
    char_probas: Sequence[Sequence[float]] | np.ndarray | None = None,
    classes: Sequence[str] | None = None,
) -> str:
    """Reconstruct plate text from per-character predictions.

    Rules:
    - Join in order.
    - Low confidence (< min_confidence) becomes ``unknown_char`` IN POSITION.
      The character is NEVER removed (removal would break exact-match alignment).
    - Optional ``plate_format`` enables position-wise constrained decoding using
      ``char_probas`` and ``classes``. Token convention (generic, not country-
      specific): 'D'=digit, 'L'=letter, 'A'=alnum, '*'=any, or a literal char.
      Example: "DDDDLLL". The caller defines the format/alphabet from TRAIN.
    - Empty prediction list returns "".

    Args:
        predictions: Predicted labels (one per segmented char), in order.
        confidences: Optional confidence per prediction.
        min_confidence: Threshold for unknown replacement.
        unknown_char: Placeholder for low-confidence positions.
        plate_format: Optional format string; default None means free prediction.
        char_probas: Optional per-char probabilities (n_chars, n_classes).
        classes: Class labels corresponding to char_probas columns.

    Returns:
        str: reconstructed plate text.
    """
    if predictions is None:
        return ""
    if not isinstance(predictions, (list, tuple, np.ndarray)):
        raise ValueError(f"predictions must be a sequence, got {type(predictions).__name__}.")
    preds = [str(p) for p in list(predictions)]
    if len(preds) == 0:
        return ""

    if not isinstance(unknown_char, str) or len(unknown_char) != 1:
        raise ValueError(f"unknown_char must be a single-character string, got {unknown_char!r}.")
    if not isinstance(min_confidence, (int, float)) or isinstance(min_confidence, bool):
        raise ValueError(f"min_confidence must be a number, got {min_confidence!r}.")
    min_confidence = float(min_confidence)

    confs: list[float | None]
    if confidences is None:
        confs = [None] * len(preds)
    else:
        if not isinstance(confidences, (list, tuple, np.ndarray)):
            raise ValueError(f"confidences must be a sequence or None, got {type(confidences).__name__}.")
        confs_raw = list(confidences)
        if len(confs_raw) != len(preds):
            raise ValueError("confidences length must match predictions length.")
        confs = [None if c is None else float(c) for c in confs_raw]

    # Optional constrained decoding by format
    if plate_format is not None:
        if char_probas is None or classes is None:
            raise ValueError("plate_format constrained decoding requires char_probas and classes.")
        probs = np.asarray(char_probas, dtype=np.float32)
        cls = [str(c) for c in list(classes)]
        if probs.ndim != 2 or probs.shape[0] != len(preds) or probs.shape[1] != len(cls):
            raise ValueError("char_probas must have shape (n_chars, n_classes) matching predictions/classes.")
        allowed = _format_class_sets(plate_format)
        # If format shorter/longer, only constrain overlapping prefix by position.
        out_chars: list[str] = []
        for i, pred in enumerate(preds):
            prob_row = probs[i]
            if i < len(allowed) and len(allowed[i]) > 0:
                allowed_set = {a.upper() for a in allowed[i]}
                mask = np.array([c.upper() in allowed_set for c in cls], dtype=bool)
                if np.any(mask):
                    masked = prob_row.copy()
                    masked[~mask] = -1.0
                    j = int(np.argmax(masked))
                    chosen = cls[j]
                    conf = float(prob_row[j])
                else:
                    chosen = pred
                    conf = confs[i] if confs[i] is not None else float(np.max(prob_row))
            else:
                j = int(np.argmax(prob_row))
                chosen = cls[j]
                conf = confs[i] if confs[i] is not None else float(prob_row[j])
            if conf < min_confidence:
                out_chars.append(unknown_char)
            else:
                out_chars.append(str(chosen))
        return "".join(out_chars)

    # Free decoding
    out: list[str] = []
    for pred, conf in zip(preds, confs):
        if conf is not None and conf < min_confidence:
            out.append(unknown_char)
        else:
            out.append(str(pred))
    return "".join(out)

def recognize_plate_characters(
    character_crops: Sequence[dict[str, Any] | np.ndarray],
    model: Any,
    feature_types: Sequence[str] = DEFAULT_FEATURE_TYPES,
    feature_config: dict[str, Any] | None = None,
    return_details: bool = False,
    min_confidence: float = 0.0,
    unknown_char: str = "?",
    plate_format: str | None = None,
) -> str | dict[str, Any]:
    """Recognize an ordered sequence of character crops.

    Args:
        character_crops: Output from segmentation (list of dicts with 'crop' and
            optionally 'bbox') or a list of images. Order is preserved.
        model: Trained model artifact/pipeline.
        feature_types/config: Feature extraction contract.
        return_details: If True, return dict with per-character details.
        min_confidence/unknown_char/plate_format: passed to reconstruction.

    Returns:
        str when return_details=False, else dict with text/n_chars/characters.
    """
    if not isinstance(return_details, bool):
        raise ValueError(f"return_details must be a boolean, got {type(return_details).__name__}.")
    if character_crops is None:
        character_crops = []
    if not isinstance(character_crops, (list, tuple)):
        raise ValueError(f"character_crops must be a list/tuple, got {type(character_crops).__name__}.")

    # Accept either raw model or save_model artifact
    if isinstance(model, dict) and "model" in model:
        metadata = model.get("metadata") or {}
        model_obj = model["model"]
        # allow metadata defaults when caller didn't pass explicit config
        if feature_config is None and isinstance(metadata.get("feature_config"), dict):
            feature_config = metadata["feature_config"]
        if feature_types == DEFAULT_FEATURE_TYPES and metadata.get("feature_types"):
            feature_types = tuple(metadata["feature_types"])
    else:
        model_obj = model
        metadata = {}

    model_obj = _require_fitted_model(model_obj)
    fts = _normalize_feature_types(feature_types)
    cfg = _feature_config_for(fts, feature_config)

    # Empty list -> explicit empty result
    if len(character_crops) == 0:
        if return_details:
            return {"text": "", "n_chars": 0, "characters": []}
        return ""

    images: list[np.ndarray] = []
    bboxes: list[Any] = []
    for i, item in enumerate(character_crops):
        if isinstance(item, dict):
            if "crop" not in item:
                raise ValueError(f"character_crops[{i}] dict must contain 'crop'.")
            images.append(item["crop"])
            bboxes.append(item.get("bbox"))
        elif isinstance(item, np.ndarray):
            images.append(item)
            bboxes.append(None)
        else:
            raise ValueError(
                f"character_crops[{i}] must be a numpy array or dict with 'crop', got {type(item).__name__}."
            )

    X = np.stack([build_feature_vector(img, feature_types=fts, feature_config=cfg) for img in images]).astype(np.float32)
    classes, probas = _predict_probas(model_obj, X)
    preds_idx = np.argmax(probas, axis=1)
    preds = [str(classes[int(i)]) for i in preds_idx]
    confs = [float(probas[i, int(preds_idx[i])]) for i in range(len(preds))]

    text = reconstruct_plate_text(
        preds,
        confidences=confs,
        min_confidence=min_confidence,
        unknown_char=unknown_char,
        plate_format=plate_format,
        char_probas=probas,
        classes=classes,
    )

    if not return_details:
        return text

    details = []
    for i, (pred, conf, bbox) in enumerate(zip(preds, confs, bboxes)):
        details.append({
            "index": i,
            "bbox": bbox,
            "label": pred,
            "confidence": conf,
            "top3": _topk_predictions(classes, probas[i], k=3),
        })
    return {
        "text": text,
        "n_chars": len(details),
        "characters": details,
        "classes": classes,
        "metadata": metadata,
    }


def _looks_like_plate_crop(image: np.ndarray) -> bool:
    """Heuristic: plate crops are usually small-ish and wide (aspect >= ~1.8)."""
    h, w = image.shape[:2]
    if h <= 0 or w <= 0:
        return False
    aspect = float(w) / float(h)
    # Conservative: typical plate crop is much wider than tall and not huge.
    return aspect >= 1.8 and max(h, w) <= 1200 and min(h, w) <= 400


def recognize_plate(
    image_or_plate_crop: np.ndarray,
    model: Any,
    detector_options: dict[str, Any] | None = None,
    segmenter_options: dict[str, Any] | None = None,
    feature_types: Sequence[str] = DEFAULT_FEATURE_TYPES,
    feature_config: dict[str, Any] | None = None,
    input_is_crop: str | bool = "auto",
    plate_format: str | None = None,
    min_confidence: float = 0.0,
    unknown_char: str = "?",
    return_debug: bool = False,
) -> dict[str, Any]:
    """End-to-end plate recognition (Phase 2 -> 3 -> 4).

    Args:
        image_or_plate_crop: Full image (BGR/gray) or plate crop.
        model: Trained model/pipeline or save_model artifact dict.
        detector_options: kwargs for detect_license_plate.
        segmenter_options: kwargs for segment_characters.
        feature_types/config: recognition feature contract.
        input_is_crop: True/False or "auto" (heuristic by aspect/size).
        plate_format: Optional constrained decoding format (caller-defined).
        return_debug: Include intermediate artifacts.

    Returns:
        dict with keys: text, n_chars, plate_bbox, characters, debug(optional).
        On detection/segmentation failure returns text="" and reason (no exception).
    """
    if not isinstance(return_debug, bool):
        raise ValueError(f"return_debug must be a boolean, got {type(return_debug).__name__}.")
    if detector_options is None:
        detector_options = {}
    if segmenter_options is None:
        segmenter_options = {}
    if not isinstance(detector_options, dict) or not isinstance(segmenter_options, dict):
        raise ValueError("detector_options and segmenter_options must be dicts.")

    # Internal imports only (DRY; avoid circular imports at module import time).
    from .detection import detect_license_plate
    from .segmentation import segment_characters

    result: dict[str, Any] = {
        "text": "",
        "n_chars": 0,
        "plate_bbox": None,
        "characters": [],
        "debug": {} if return_debug else None,
    }

    try:
        if not isinstance(image_or_plate_crop, np.ndarray):
            raise ValueError(f"image_or_plate_crop must be numpy.ndarray, got {type(image_or_plate_crop).__name__}.")
        if image_or_plate_crop.size == 0:
            raise ValueError("image_or_plate_crop is empty.")

        if isinstance(input_is_crop, str):
            mode = input_is_crop.strip().lower()
            if mode != "auto":
                raise ValueError("input_is_crop string must be 'auto'.")
            is_crop = _looks_like_plate_crop(image_or_plate_crop)
        elif isinstance(input_is_crop, bool):
            is_crop = input_is_crop
        else:
            raise ValueError("input_is_crop must be True, False, or 'auto'.")

        plate_crop = image_or_plate_crop
        plate_bbox = None
        detection = None
        if not is_crop:
            detection = detect_license_plate(image_or_plate_crop, **detector_options)
            if not bool(detection.get("found")) or detection.get("plate_crop") is None:
                result["debug"] = {"reason": "plate_not_detected", "detection": detection} if return_debug else None
                result["n_chars"] = 0
                return result
            plate_crop = detection["plate_crop"]
            plate_bbox = detection.get("bbox")

        seg = segment_characters(plate_crop, return_debug=return_debug, **segmenter_options)
        if isinstance(seg, tuple):
            chars, seg_debug = seg
        else:
            chars, seg_debug = seg, None

        if not chars:
            result["plate_bbox"] = plate_bbox
            result["debug"] = {"reason": "no_characters_segmented", "detection": detection, "segmentation": seg_debug} if return_debug else None
            return result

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
        result["text"] = str(rec.get("text", ""))
        result["n_chars"] = int(rec.get("n_chars", 0))
        result["plate_bbox"] = plate_bbox
        result["characters"] = rec.get("characters", [])
        if return_debug:
            result["debug"] = {
                "is_crop": is_crop,
                "detection": detection,
                "segmentation": seg_debug,
                "recognition": {k: v for k, v in rec.items() if k != "characters"},
            }
        return result
    except Exception as exc:
        # No exceptions out for detection/segmentation/recognition failures.
        if return_debug:
            result["debug"] = {"reason": "recognition_error", "error": str(exc)}
        result["text"] = ""
        result["n_chars"] = 0
        result["characters"] = []
        return result
