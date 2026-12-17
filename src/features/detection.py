"""License plate detection utilities (Phase 2).

This module contains the low-level image operations used to highlight
plate-like structures before contour analysis, plus the ``detect_license_plate``
orchestrator that returns the phase contract consumed by ``main.py``.
"""

from __future__ import annotations

import cv2
import numpy as np

try:  # Imported as part of the ``src.features`` package.
    from .preprocessing import to_grayscale, validate_image
except ImportError:  # Executed directly as a script.
    from src.features.preprocessing import to_grayscale, validate_image


_VALID_SOBEL_KSIZES = {1, 3, 5, 7}


def apply_sobel_x(image: np.ndarray, ksize: int = 3) -> np.ndarray:
    """Compute the horizontal gradient of an image using the Sobel operator.

    Sobel in the X direction highlights vertical intensity changes, which are
    exactly the kind of transitions produced by the left/right edges of the
    characters and the borders of a license plate. The result is converted to
    ``uint8`` (absolute magnitude) so it can be displayed and used by the next
    detection steps.

    Args:
        image (np.ndarray): Input image (grayscale or BGR/RGB color). Color
            images are converted to grayscale first.
        ksize (int): Sobel kernel size. Must be one of ``1, 3, 5, 7``.

    Returns:
        np.ndarray: Gradient magnitude image in the X direction, ``uint8`` and
        the same spatial size as the input.

    Raises:
        ValueError: If the image is invalid or ``ksize`` is not a valid Sobel
            kernel size.
    """
    if (
        not isinstance(ksize, int)
        or isinstance(ksize, bool)
        or ksize not in _VALID_SOBEL_KSIZES
    ):
        raise ValueError(
            f"ksize must be one of {sorted(_VALID_SOBEL_KSIZES)}, got {ksize!r}."
        )

    gray = to_grayscale(image)

    # Use a signed type to avoid clipping negative gradients, then take the
    # absolute value and scale to uint8.
    gradient_x = cv2.Sobel(gray, cv2.CV_64F, 1, 0, ksize=ksize)
    gradient_x = cv2.convertScaleAbs(gradient_x)

    if gradient_x.dtype != np.uint8:
        gradient_x = np.clip(gradient_x, 0, 255).astype(np.uint8)

    return gradient_x


def _normalize_kernel_size(
    kernel_size: int | tuple[int, int] | list[int],
    *,
    name: str = "kernel_size",
) -> tuple[int, int]:
    """Validate and normalize a morphological kernel size."""
    if isinstance(kernel_size, int) and not isinstance(kernel_size, bool):
        kernel_size = (kernel_size, kernel_size)

    if (
        not isinstance(kernel_size, (tuple, list))
        or len(kernel_size) != 2
        or not all(
            isinstance(value, int) and not isinstance(value, bool) and value > 0
            for value in kernel_size
        )
    ):
        raise ValueError(
            f"{name} must be a positive integer or a pair of positive integers, "
            f"got {kernel_size!r}."
        )
    return (int(kernel_size[0]), int(kernel_size[1]))


def _rect_kernel(kernel_size: tuple[int, int]) -> np.ndarray:
    """Return a rectangular structuring element."""
    return cv2.getStructuringElement(cv2.MORPH_RECT, kernel_size)


def apply_blackhat(
    image: np.ndarray,
    kernel_size: tuple[int, int] = (15, 5),
) -> np.ndarray:
    """Highlight dark structures on a lighter background using a Black-hat.

    A Black-hat (closing minus the original image) emphasizes small dark
    regions surrounded by brighter pixels. License plates usually contain dark
    characters over a light background, so a wide rectangular kernel
    (``width > height``) captures the plate structure and character strokes
    while ignoring larger dark areas of the vehicle.

    Args:
        image (np.ndarray): Input image (grayscale or BGR/RGB color). Color
            images are converted to grayscale first.
        kernel_size (tuple[int, int]): Structuring element size as
            ``(width, height)``. Both values must be positive integers. A
            single positive integer is also accepted and used as a square
            kernel.

    Returns:
        np.ndarray: Black-hat response image, ``uint8`` and the same spatial
        size as the input.

    Raises:
        ValueError: If the image is invalid or ``kernel_size`` is not valid.
    """
    kernel_size = _normalize_kernel_size(kernel_size)
    gray = to_grayscale(image)

    kernel = _rect_kernel(kernel_size)
    blackhat = cv2.morphologyEx(gray, cv2.MORPH_BLACKHAT, kernel)

    if blackhat.dtype != np.uint8:
        blackhat = np.clip(blackhat, 0, 255).astype(np.uint8)

    return blackhat


def apply_tophat(
    image: np.ndarray,
    kernel_size: tuple[int, int] = (31, 9),
) -> np.ndarray:
    """Highlight bright structures on a darker background using a Top-hat.

    A Top-hat (original minus opening) emphasizes bright regions surrounded by
    darker pixels. It complements the black-hat path for light plates with dark
    text that produce strong bright rectangular responses.

    Args:
        image (np.ndarray): Input image (grayscale or BGR/RGB color).
        kernel_size (tuple[int, int]): Rectangular structuring element as
            ``(width, height)``.

    Returns:
        np.ndarray: Top-hat response image, ``uint8``.
    """
    kernel_size = _normalize_kernel_size(kernel_size)
    gray = to_grayscale(image)
    tophat = cv2.morphologyEx(gray, cv2.MORPH_TOPHAT, _rect_kernel(kernel_size))
    if tophat.dtype != np.uint8:
        tophat = np.clip(tophat, 0, 255).astype(np.uint8)
    return tophat


_VALID_BINARIZE_METHODS = {"binary", "otsu", "adaptive_gaussian"}


def _close_binary(binary: np.ndarray, kernel_size: tuple[int, int] = (17, 3)) -> np.ndarray:
    """Close a binary image horizontally to connect plate regions."""
    kernel_size = _normalize_kernel_size(kernel_size, name="close kernel_size")
    closed = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, _rect_kernel(kernel_size))
    if closed.dtype != np.uint8:
        closed = np.clip(closed, 0, 255).astype(np.uint8)
    return closed
_VALID_EDGE_METHODS = {"canny", "sobel_x"}


def _validate_threshold_params(
    threshold: float,
    max_value: float,
) -> None:
    """Validate common threshold parameter types and ranges."""
    if not isinstance(threshold, (int, float)) or isinstance(threshold, bool):
        raise ValueError(f"threshold must be a number, got {threshold!r}.")
    if not isinstance(max_value, (int, float)) or isinstance(max_value, bool):
        raise ValueError(f"max_value must be a number, got {max_value!r}.")
    if not 0 <= max_value <= 255:
        raise ValueError(f"max_value must be within [0, 255], got {max_value!r}.")


def binarize_image(
    image: np.ndarray,
    method: str = "otsu",
    threshold: float = 127,
    max_value: float = 255,
    block_size: int = 11,
    c: float = 2,
) -> tuple[np.ndarray, float | None]:
    """Binarize an image to separate candidate plate regions.

    Supported methods:
        ``"binary"``: global threshold with ``cv2.THRESH_BINARY``.
        ``"otsu"``: global threshold automatically selected by Otsu.
        ``"adaptive_gaussian"``: local Gaussian adaptive threshold, useful for
        uneven illumination.

    Args:
        image (np.ndarray): Input image (grayscale or color; color images are
            converted to grayscale first).
        method (str): One of ``"binary"``, ``"otsu"`` or
            ``"adaptive_gaussian"`` (case-insensitive).
        threshold (float): Threshold value used when ``method="binary"``.
        max_value (float): Value assigned to pixels that pass the threshold.
        block_size (int): Neighborhood size for adaptive thresholding. Must be
            an odd integer greater than 1.
        c (float): Constant subtracted from the adaptive threshold mean.

    Returns:
        tuple[np.ndarray, float | None]: ``(binary, thresh_value)`` where
        ``binary`` is a ``uint8`` image (0/``max_value``). ``thresh_value`` is
        the applied threshold for ``"binary"``, the Otsu-computed threshold for
        ``"otsu"``, and ``None`` for ``"adaptive_gaussian"``.

    Raises:
        ValueError: If the image, method or parameters are invalid.
    """
    if not isinstance(method, str):
        raise ValueError(f"method must be a string, got {type(method).__name__}.")
    method = method.lower()
    if method not in _VALID_BINARIZE_METHODS:
        raise ValueError(
            f"method must be one of {sorted(_VALID_BINARIZE_METHODS)}, "
            f"got {method!r}."
        )

    _validate_threshold_params(threshold, max_value)

    if (
        not isinstance(block_size, int)
        or isinstance(block_size, bool)
        or block_size <= 1
        or block_size % 2 == 0
    ):
        raise ValueError(
            f"block_size must be an odd integer > 1, got {block_size!r}."
        )

    gray = to_grayscale(image)

    if method == "binary":
        _, binary = cv2.threshold(
            gray,
            float(threshold),
            float(max_value),
            cv2.THRESH_BINARY,
        )
        applied_threshold: float | None = float(threshold)
    elif method == "otsu":
        applied_threshold, binary = cv2.threshold(
            gray,
            0,
            float(max_value),
            cv2.THRESH_BINARY + cv2.THRESH_OTSU,
        )
        applied_threshold = float(applied_threshold)
    else:  # adaptive_gaussian
        binary = cv2.adaptiveThreshold(
            gray,
            float(max_value),
            cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
            cv2.THRESH_BINARY,
            block_size,
            float(c),
        )
        applied_threshold = None

    if binary.dtype != np.uint8:
        binary = np.clip(binary, 0, 255).astype(np.uint8)

    return binary, applied_threshold


def detect_edges(
    image: np.ndarray,
    method: str = "canny",
    canny_threshold1: float = 100,
    canny_threshold2: float = 200,
) -> np.ndarray:
    """Detect edges in an image.

    Args:
        image (np.ndarray): Input image (grayscale or color; color images are
            converted to grayscale first).
        method (str): ``"canny"`` (default) or ``"sobel_x"``.
        canny_threshold1 (float): Lower Canny hysteresis threshold. Must be >= 0.
        canny_threshold2 (float): Upper Canny hysteresis threshold. Must be >= 0.

    Returns:
        np.ndarray: ``uint8`` edge image (0/255) with the same spatial size as
        the input.

    Raises:
        ValueError: If the image, method or thresholds are invalid.
    """
    if not isinstance(method, str):
        raise ValueError(f"method must be a string, got {type(method).__name__}.")
    method = method.lower()
    if method not in _VALID_EDGE_METHODS:
        raise ValueError(
            f"method must be one of {sorted(_VALID_EDGE_METHODS)}, got {method!r}."
        )

    if (
        not isinstance(canny_threshold1, (int, float))
        or isinstance(canny_threshold1, bool)
        or canny_threshold1 < 0
    ):
        raise ValueError(
            "canny_threshold1 must be a non-negative number, "
            f"got {canny_threshold1!r}."
        )
    if (
        not isinstance(canny_threshold2, (int, float))
        or isinstance(canny_threshold2, bool)
        or canny_threshold2 < 0
    ):
        raise ValueError(
            "canny_threshold2 must be a non-negative number, "
            f"got {canny_threshold2!r}."
        )

    if method == "sobel_x":
        return apply_sobel_x(image)

    gray = to_grayscale(image)
    edges = cv2.Canny(
        gray,
        float(canny_threshold1),
        float(canny_threshold2),
    )

    if edges.dtype != np.uint8:
        edges = np.clip(edges, 0, 255).astype(np.uint8)

    return edges


def find_contours(binary_or_edges: np.ndarray) -> list[np.ndarray]:
    """Find external contours in a binary or edge image.

    Args:
        binary_or_edges (np.ndarray): Single-channel binary/edge image. Color
            images are converted to grayscale defensively.

    Returns:
        list[np.ndarray]: Contours found in the image. The list is empty when no
        contours are detected.

    Raises:
        ValueError: If the input is not a valid image array.

    Notes:
        Compatible with OpenCV versions returning either two
        (``contours, hierarchy``) or three
        (``image, contours, hierarchy``) values from ``cv2.findContours``.
    """
    if binary_or_edges is None:
        raise ValueError("Input image is None. Provide a binary or edge image.")
    if not isinstance(binary_or_edges, np.ndarray):
        raise ValueError(
            "Input image must be a numpy.ndarray, got "
            f"{type(binary_or_edges).__name__}."
        )
    if binary_or_edges.size == 0:
        raise ValueError("Input image is empty. Provide a non-empty image array.")

    image = binary_or_edges
    if image.ndim == 3:
        image = to_grayscale(image)
    if image.dtype != np.uint8:
        image = np.clip(image, 0, 255).astype(np.uint8)

    image = np.ascontiguousarray(image)
    result = cv2.findContours(
        image,
        cv2.RETR_EXTERNAL,
        cv2.CHAIN_APPROX_SIMPLE,
    )
    # OpenCV 3 returns (image, contours, hierarchy); OpenCV 4 returns
    # (contours, hierarchy).
    contours = result[-2]
    return list(contours)


def get_bounding_boxes(
    contours: list[np.ndarray],
    min_area: float = 500,
) -> list[dict[str, int | float]]:
    """Compute axis-aligned bounding boxes for contours, filtered by area.

    Args:
        contours (list[np.ndarray]): Contours returned by ``find_contours``.
        min_area (float): Minimum contour area to keep. Must be >= 0.

    Returns:
        list[dict[str, int | float]]: Bounding boxes sorted by area in
        descending order. Each box contains ``x``, ``y``, ``w``, ``h`` and
        ``area``.

    Raises:
        ValueError: If ``min_area`` is invalid.
    """
    if (
        not isinstance(min_area, (int, float))
        or isinstance(min_area, bool)
        or min_area < 0
    ):
        raise ValueError(f"min_area must be a non-negative number, got {min_area!r}.")

    boxes: list[dict[str, int | float]] = []
    for contour in contours:
        area = float(cv2.contourArea(contour))
        if area < min_area:
            continue
        x, y, w, h = cv2.boundingRect(contour)
        boxes.append(
            {
                "x": int(x),
                "y": int(y),
                "w": int(w),
                "h": int(h),
                "area": area,
            }
        )

    boxes.sort(key=lambda box: float(box["area"]), reverse=True)
    return boxes


def _position_score(image_shape: tuple[int, ...], bbox: dict[str, int]) -> float:
    """Soft prior: plates are usually in the lower-middle area of the frame."""
    _, y, _, h = _bbox_to_xywh(bbox)
    center_y = (y + h / 2.0) / max(1.0, float(image_shape[0]))
    return float(np.exp(-0.5 * ((center_y - 0.67) / 0.20) ** 2))


def _dark_frame_penalty(image: np.ndarray, bbox: dict[str, int]) -> float:
    """Penalize dark/uniform border frames that look plate-like but contain no text."""
    gray = to_grayscale(image)
    x, y, w, h = _bbox_to_xywh(bbox)
    roi = gray[y : y + h, x : x + w]
    if roi.size == 0 or w < 12 or h < 8:
        return 0.0
    m = max(2, int(round(min(h, w) * 0.12)))
    m = min(m, h // 2, w // 2)
    if m < 1:
        return 0.0
    border = np.concatenate([roi[:m, :].ravel(), roi[-m:, :].ravel(), roi[:, :m].ravel(), roi[:, -m:].ravel()])
    inner = roi[m : h - m, m : w - m]
    if inner.size == 0:
        inner = roi
    border_mean = float(np.mean(border))
    inner_mean = float(np.mean(inner))
    inner_std = float(np.std(inner))
    # local binarization to estimate text-like interior components
    inner_blur = cv2.GaussianBlur(inner, (3, 3), 0)
    _, bw = cv2.threshold(inner_blur, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    # choose polarity with fewer foreground pixels as potential text
    fg = (bw > 0).astype(np.uint8)
    if fg.mean() > 0.5:
        fg = 1 - fg
    fg_ratio = float(fg.mean())
    num, _labels, stats, _ = cv2.connectedComponentsWithStats((fg * 255).astype(np.uint8), connectivity=8)
    plausible = 0
    for i in range(1, num):
        _x, _y, cw, ch, area = [int(v) for v in stats[i]]
        if ch < inner.shape[0] * 0.25 or ch > inner.shape[0] * 0.95:
            continue
        ar = cw / max(float(ch), 1.0)
        if 0.1 <= ar <= 1.2 and area >= 0.003 * inner.size:
            plausible += 1
    penalty = 0.0
    # black frame around brighter/flat interior is a common false positive
    if border_mean + 18.0 < inner_mean and inner_std < 55.0:
        penalty += 0.18
    if border_mean < 70 and inner_std < 45 and plausible <= 1:
        penalty += 0.18
    if fg_ratio < 0.01 or plausible == 0:
        penalty += 0.08
    if plausible >= 3:
        penalty *= 0.25
    return float(min(0.35, penalty))


def _score_candidate(
    image: np.ndarray,
    bbox: dict[str, int],
    contour: np.ndarray,
    base: dict[str, float],
) -> dict[str, object]:
    """Combine geometric and content cues into a normalized score.

    Each cue is normalized to [0, 1] and combined with explicit weights.
    The score ranks candidates only; hard acceptance is controlled elsewhere.
    """
    edge_score = float(np.clip(_edge_contrast_score(image, bbox), 0.0, 1.0))
    vertical_density = float(np.clip(_vertical_edge_density_score(image, bbox), 0.0, 1.0))
    contrast_score = float(np.clip(_internal_contrast_score(image, bbox), 0.0, 1.0))
    char_score = float(np.clip(_char_cue_score(image, bbox), 0.0, 1.0))
    position_score = float(np.clip(_position_score(image.shape, bbox), 0.0, 1.0))
    border_penalty = 0.0
    x, y, w, h = _bbox_to_xywh(bbox)
    if x <= 2 or y <= 2 or (x + w) >= image.shape[1] - 2 or (y + h) >= image.shape[0] - 2:
        border_penalty = 0.12
    dark_frame_penalty = _dark_frame_penalty(image, bbox)
    content_penalty = 0.0
    # Strong geometry but no text-like content: common black border / trim false positive.
    if char_score < 0.12 and vertical_density < 0.12:
        content_penalty += 0.10
    if char_score < 0.05 and contrast_score < 0.20:
        content_penalty += 0.08
    if char_score < 0.08 and dark_frame_penalty >= 0.18:
        content_penalty += 0.12

    weights = {
        "aspect": 0.20,
        "area": 0.12,
        "rectangularity": 0.10,
        "edge": 0.14,
        "vertical_density": 0.16,
        "contrast": 0.10,
        "char": 0.14,
        "position": 0.04,
    }
    score = (
        weights["aspect"] * float(base["aspect_score"])
        + weights["area"] * float(base["area_score"])
        + weights["rectangularity"] * min(1.0, float(base["rectangularity"]) / 0.70)
        + weights["edge"] * edge_score
        + weights["vertical_density"] * vertical_density
        + weights["contrast"] * contrast_score
        + weights["char"] * char_score
        + weights["position"] * position_score
        - border_penalty
        - dark_frame_penalty
        - content_penalty
    )
    # Hard downrank for obvious dark/empty frames (still keep as last-resort candidate).
    hard_reject = dark_frame_penalty >= 0.26 and char_score < 0.15 and vertical_density < 0.15
    if hard_reject:
        score *= 0.35
    score = float(max(0.0, min(1.0, score)))

    area = float(cv2.contourArea(contour))
    if area <= 0:
        area = float(w * h)
    return {
        "bbox": bbox,
        "contour": contour,
        "score": score,
        "score_weights": weights,
        "area": area,
        "aspect_ratio": float(base["aspect_ratio"]),
        "rectangularity": float(base["rectangularity"]),
        "relative_area": float(base["relative_area"]),
        "edge_score": edge_score,
        "vertical_edge_density": vertical_density,
        "contrast_score": contrast_score,
        "char_score": char_score,
        "position_score": position_score,
        "border_penalty": border_penalty,
        "dark_frame_penalty": dark_frame_penalty,
        "content_penalty": content_penalty,
        "hard_reject_empty_frame": bool(hard_reject),
    }


def _candidate_from_contour(
    contour: np.ndarray,
    image: np.ndarray,
    *,
    min_area: float,
    aspect_ratio_range: tuple[float, float],
    min_rectangularity: float,
    strict_gates: bool = True,
) -> dict[str, object] | None:
    """Build a scored candidate from one contour, or return ``None``."""
    if not isinstance(contour, np.ndarray) or contour.size == 0:
        return None

    area = float(cv2.contourArea(contour))
    if area < min_area:
        return None

    x, y, w, h = cv2.boundingRect(contour)
    if w <= 0 or h <= 0:
        return None

    base = _candidate_base_score(
        area=area,
        width=w,
        height=h,
        image_shape=image.shape,
        aspect_ratio_range=aspect_ratio_range,
        strict_gates=strict_gates,
    )
    if base is None:
        return None
    if strict_gates and base["rectangularity"] < min_rectangularity:
        return None

    bbox = {"x": int(x), "y": int(y), "w": int(w), "h": int(h)}
    cand = _score_candidate(image, bbox, contour, base)
    cand["gate_profile"] = "strict" if strict_gates else "legacy_fallback"
    return cand


def _candidate_from_rect(
    rect: tuple[int, int, int, int],
    contour: np.ndarray,
    image: np.ndarray,
    *,
    min_area: float,
    aspect_ratio_range: tuple[float, float],
    min_rectangularity: float,
    strict_gates: bool = True,
) -> dict[str, object] | None:
    """Build a scored candidate from a rectangle and source contour."""
    x, y, w, h = (int(rect[0]), int(rect[1]), int(rect[2]), int(rect[3]))
    if w <= 0 or h <= 0:
        return None
    area = float(cv2.contourArea(contour))
    if area <= 0:
        area = float(w * h)
    if area < min_area:
        return None

    base = _candidate_base_score(
        area=area,
        width=w,
        height=h,
        image_shape=image.shape,
        aspect_ratio_range=aspect_ratio_range,
        strict_gates=strict_gates,
    )
    if base is None:
        return None
    if strict_gates and base["rectangularity"] < min_rectangularity * 0.75:
        return None

    bbox = {"x": x, "y": y, "w": w, "h": h}
    cand = _score_candidate(image, bbox, contour, base)
    cand["gate_profile"] = "strict" if strict_gates else "legacy_fallback"
    return cand


def generate_plate_candidates(
    image: np.ndarray,
    *,
    min_plate_area: float = 500,
    aspect_ratio_range: tuple[float, float] = (1.2, 6.8),
    min_rectangularity: float = 0.25,
    strict_gates: bool = True,
) -> list[dict[str, object]]:
    """Generate deduplicated plate candidates from multiple feature routes.

    Routes target plate cues from different angles: horizontal gradients (Sobel X),
    dark-on-light characters (black-hat), bright plate regions (top-hat) and local
    contrast (morphological gradient). Each binary mask is closed horizontally so
    character fragments merge into a plate-sized contour before contour extraction.
    """
    validate_image(image)
    gray = to_grayscale(image)
    height, width = gray.shape[:2]
    image_area = float(height * width)
    min_area = max(float(min_plate_area), 0.0005 * image_area)

    sobel_x = cv2.convertScaleAbs(cv2.Sobel(gray, cv2.CV_64F, 1, 0, ksize=3))
    sobel_binary, _ = binarize_image(sobel_x, method="otsu")
    blackhat = apply_blackhat(gray, (15, 5))
    blackhat_binary, _ = binarize_image(blackhat, method="otsu")
    tophat = apply_tophat(gray, (31, 9))
    tophat_binary, _ = binarize_image(tophat, method="otsu")
    gradient = cv2.morphologyEx(
        gray,
        cv2.MORPH_GRADIENT,
        cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5)),
    )
    gradient_binary, _ = binarize_image(gradient, method="otsu")

    routes = [
        ("sobel", _close_binary(sobel_binary, (41, 5))),
        ("tophat", _close_binary(tophat_binary, (21, 3))),
        ("blackhat", _close_binary(blackhat_binary, (17, 3))),
        ("gradient", _close_binary(gradient_binary, (17, 3))),
    ]

    candidates: list[dict[str, object]] = []
    for route_name, binary in routes:
        for contour in find_contours(binary):
            candidate = _candidate_from_contour(
                contour,
                gray,
                min_area=min_area,
                aspect_ratio_range=aspect_ratio_range,
                min_rectangularity=min_rectangularity,
                strict_gates=strict_gates,
            )
            if candidate is not None:
                candidate["route"] = route_name
                candidates.append(candidate)

            rect = cv2.minAreaRect(contour)
            box = cv2.boxPoints(rect)
            x, y, w, h = cv2.boundingRect(np.array(box, dtype=np.float32))
            rect_candidate = _candidate_from_rect(
                (x, y, w, h),
                contour,
                gray,
                min_area=min_area,
                aspect_ratio_range=aspect_ratio_range,
                min_rectangularity=min_rectangularity,
                strict_gates=strict_gates,
            )
            if rect_candidate is not None:
                rect_candidate["route"] = f"{route_name}_rect"
                candidates.append(rect_candidate)

    candidates.sort(key=lambda item: float(item["score"]), reverse=True)
    kept: list[dict[str, object]] = []
    for candidate in candidates:
        bbox = candidate["bbox"]
        duplicate = False
        for index, other in enumerate(kept):
            if _bbox_iou(bbox, other["bbox"]) >= 0.45:
                duplicate = True
                if float(candidate["score"]) > float(other["score"]):
                    kept[index] = candidate
                break
        if not duplicate:
            kept.append(candidate)
    kept.sort(key=lambda item: float(item["score"]), reverse=True)
    return kept


def _legacy_plate_candidates(
    gray: np.ndarray,
    *,
    min_plate_area: float,
    aspect_ratio_range: tuple[float, float],
    min_rectangularity: float,
) -> list[dict[str, object]]:
    """Legacy route (blackhat+otsu+geometric selector) for no-regression."""
    bh = apply_blackhat(gray)
    binary, _ = binarize_image(bh, method="otsu")
    contours = find_contours(binary)
    legacy = select_plate_candidate(
        contours,
        gray.shape,
        min_area=min_plate_area,
        aspect_ratio_range=aspect_ratio_range,
        min_rectangularity=min_rectangularity,
        image=None,
    )
    if legacy is None:
        return []
    bbox = legacy["bbox"]
    candidate = _candidate_from_contour(
        legacy["contour"],
        gray,
        min_area=float(min_plate_area),
        aspect_ratio_range=aspect_ratio_range,
        min_rectangularity=min_rectangularity,
        strict_gates=False,
    )
    if candidate is None:
        candidate = {
            "bbox": {"x": int(bbox["x"]), "y": int(bbox["y"]), "w": int(bbox["w"]), "h": int(bbox["h"])},
            "contour": legacy["contour"],
            "score": 0.0,
            "area": float(legacy.get("area", bbox["w"] * bbox["h"])),
            "aspect_ratio": float(legacy.get("aspect_ratio", bbox["w"] / max(bbox["h"], 1))),
            "rectangularity": float(legacy.get("rectangularity", 0.0)),
            "relative_area": float(legacy.get("relative_area", 0.0)),
            "edge_score": 0.0,
            "vertical_edge_density": 0.0,
            "contrast_score": 0.0,
            "char_score": 0.0,
            "position_score": 0.0,
        }
    candidate["route"] = "legacy_blackhat_otsu"
    candidate["legacy_accepted"] = True
    candidate["gate_profile"] = "legacy_accepted"
    # Preserve old acceptance; score ranks among accepted candidates.
    candidate["legacy_score"] = float(legacy.get("score", 0.0))
    candidate["score"] = max(float(candidate.get("score", 0.0)), 0.35 + 0.5 * float(legacy.get("score", 0.0)))
    return [candidate]


def select_plate_candidate(
    contours: list[np.ndarray],
    image_shape: tuple[int, ...],
    min_area: float = 1500,
    aspect_ratio_range: tuple[float, float] = (2.0, 6.5),
    min_rectangularity: float = 0.3,
    image: np.ndarray | None = None,
) -> dict[str, object] | None:
    """Select the contour that most likely corresponds to a license plate.

    When ``image`` is provided, candidates are scored with geometric priors plus
    border/character cues derived from the image. Without an image, the legacy
    geometric scorer is used for backward compatibility.

    Args:
        contours (list[np.ndarray]): Contours returned by ``find_contours``.
        image_shape (tuple[int, ...]): Shape of the image the contours belong
            to, ``(height, width)`` or ``(height, width, channels)``.
        min_area (float): Minimum contour area to consider. Must be >= 0.
        aspect_ratio_range (tuple[float, float]): Accepted
            ``(min_ratio, max_ratio)`` range for ``width / height``.
        min_rectangularity (float): Minimum ``contour_area / bbox_area`` ratio.
        image (np.ndarray | None): Optional image used for enhanced scoring.

    Returns:
        dict[str, object] | None: Best candidate dict, or ``None``.
    """
    if not isinstance(contours, (list, tuple)):
        raise ValueError(
            f"contours must be a list or tuple, got {type(contours).__name__}."
        )

    if (
        not isinstance(image_shape, (tuple, list))
        or len(image_shape) < 2
        or not all(
            isinstance(value, (int, float))
            and not isinstance(value, bool)
            and value > 0
            for value in image_shape[:2]
        )
    ):
        raise ValueError(
            "image_shape must be a (height, width) pair of positive numbers, "
            f"got {image_shape!r}."
        )

    if (
        not isinstance(min_area, (int, float))
        or isinstance(min_area, bool)
        or min_area < 0
    ):
        raise ValueError(f"min_area must be a non-negative number, got {min_area!r}.")

    if (
        not isinstance(aspect_ratio_range, (tuple, list))
        or len(aspect_ratio_range) != 2
        or not all(
            isinstance(value, (int, float))
            and not isinstance(value, bool)
            and value > 0
            for value in aspect_ratio_range
        )
        or aspect_ratio_range[0] > aspect_ratio_range[1]
    ):
        raise ValueError(
            "aspect_ratio_range must be an ordered pair of positive numbers, "
            f"got {aspect_ratio_range!r}."
        )

    if (
        not isinstance(min_rectangularity, (int, float))
        or isinstance(min_rectangularity, bool)
        or not 0 <= min_rectangularity <= 1
    ):
        raise ValueError(
            "min_rectangularity must be within [0, 1], "
            f"got {min_rectangularity!r}."
        )

    if image is not None:
        validate_image(image)
        gray = to_grayscale(image)
        best: dict[str, object] | None = None
        for contour in contours:
            candidate = _candidate_from_contour(
                contour,
                gray,
                min_area=float(min_area),
                aspect_ratio_range=(float(aspect_ratio_range[0]), float(aspect_ratio_range[1])),
                min_rectangularity=float(min_rectangularity),
            )
            if candidate is None:
                continue
            if best is None or float(candidate["score"]) > float(best["score"]):
                best = candidate
        return best

    height, width = float(image_shape[0]), float(image_shape[1])
    image_area = height * width
    min_ratio, max_ratio = (float(value) for value in aspect_ratio_range)
    target_ratio = min(max(4.5, min_ratio), max_ratio)

    best = None
    for contour in contours:
        if not isinstance(contour, np.ndarray) or contour.size == 0:
            continue

        area = float(cv2.contourArea(contour))
        if area < min_area:
            continue

        x, y, w, h = cv2.boundingRect(contour)
        if w <= 0 or h <= 0:
            continue

        aspect_ratio = float(w) / float(h)
        if not min_ratio <= aspect_ratio <= max_ratio:
            continue

        rectangularity = area / float(w * h)
        if rectangularity < min_rectangularity:
            continue

        relative_area = area / image_area if image_area else 0.0
        aspect_score = max(
            0.0,
            1.0 - abs(aspect_ratio - target_ratio) / target_ratio,
        )
        size_score = min(relative_area / 0.25, 1.0)
        score = (
            0.50 * min(rectangularity, 1.0)
            + 0.35 * aspect_score
            + 0.15 * size_score
        )

        candidate: dict[str, object] = {
            "bbox": {"x": int(x), "y": int(y), "w": int(w), "h": int(h)},
            "contour": contour,
            "score": float(score),
            "area": area,
            "aspect_ratio": aspect_ratio,
            "rectangularity": float(rectangularity),
            "relative_area": float(relative_area),
        }

        if best is None or float(candidate["score"]) > float(best["score"]):
            best = candidate

    return best


def _bbox_to_xywh(
    bbox: dict[str, int | float] | tuple[int | float, ...] | list[int | float],
) -> tuple[int, int, int, int]:
    """Normalise a bounding box to an ``(x, y, w, h)`` integer tuple."""
    if isinstance(bbox, dict):
        missing = [key for key in ("x", "y", "w", "h") if key not in bbox]
        if missing:
            raise ValueError(f"bbox is missing required keys: {missing}.")
        values = [bbox["x"], bbox["y"], bbox["w"], bbox["h"]]
    elif isinstance(bbox, (tuple, list)):
        if len(bbox) != 4:
            raise ValueError(
                f"bbox must contain exactly four values (x, y, w, h), got {bbox!r}."
            )
        values = list(bbox)
    else:
        raise ValueError(
            "bbox must be a dict or a sequence of four numbers, got "
            f"{type(bbox).__name__}."
        )

    if not all(
        isinstance(value, (int, float)) and not isinstance(value, bool)
        for value in values
    ):
        raise ValueError(f"bbox values must be numbers, got {bbox!r}.")

    x, y, w, h = (int(round(float(value))) for value in values)
    if w <= 0 or h <= 0:
        raise ValueError(f"bbox width and height must be positive, got {bbox!r}.")
    return x, y, w, h


def crop_region(
    image: np.ndarray,
    bbox: dict[str, int | float] | tuple[int | float, ...] | list[int | float],
    padding: int = 0,
) -> np.ndarray:
    """Crop a region of an image, clamping it to the image boundaries.

    Args:
        image (np.ndarray): Source image (grayscale or color).
        bbox (dict | tuple | list): Region as a ``{x, y, w, h}`` dict or an
            ``(x, y, w, h)`` sequence.
        padding (int): Extra pixels added around the box on every side. Must be
            a non-negative integer.

    Returns:
        np.ndarray: A copy of the cropped region.

    Raises:
        ValueError: If the image or bbox is invalid, ``padding`` is negative,
            or the region does not overlap the image.
    """
    validate_image(image)

    if (
        not isinstance(padding, int)
        or isinstance(padding, bool)
        or padding < 0
    ):
        raise ValueError(f"padding must be a non-negative integer, got {padding!r}.")

    x, y, w, h = _bbox_to_xywh(bbox)
    height, width = image.shape[:2]

    x0 = max(0, x - padding)
    y0 = max(0, y - padding)
    x1 = min(width, x + w + padding)
    y1 = min(height, y + h + padding)

    if x1 <= x0 or y1 <= y0:
        raise ValueError(
            f"bbox {bbox!r} does not overlap the {width}x{height} image."
        )

    return image[y0:y1, x0:x1].copy()


def _validate_points(points: object) -> np.ndarray:
    """Validate four ``(x, y)`` points and return them as ``float32``."""
    try:
        array = np.asarray(points, dtype=np.float32).reshape(-1, 2)
    except (TypeError, ValueError) as exc:
        raise ValueError(
            "points must be a sequence of four (x, y) pairs."
        ) from exc

    if array.shape != (4, 2):
        raise ValueError(
            f"points must contain exactly four (x, y) pairs, got shape {array.shape}."
        )
    return array


def _order_points(points: np.ndarray) -> np.ndarray:
    """Order four points as top-left, top-right, bottom-right, bottom-left."""
    ordered = np.zeros((4, 2), dtype=np.float32)
    sums = points.sum(axis=1)
    differences = np.diff(points, axis=1).ravel()

    ordered[0] = points[np.argmin(sums)]
    ordered[2] = points[np.argmax(sums)]
    ordered[1] = points[np.argmin(differences)]
    ordered[3] = points[np.argmax(differences)]
    return ordered


def _quad_from_contour(contour: np.ndarray) -> np.ndarray | None:
    """Estimate the four corners of a contour, or return ``None``."""
    if not isinstance(contour, np.ndarray) or contour.size == 0:
        raise ValueError("contour must be a non-empty numpy array.")

    try:
        points = contour.reshape(-1, 2).astype(np.float32)
    except ValueError as exc:
        raise ValueError(
            "contour must contain (x, y) point pairs."
        ) from exc

    if points.shape[0] < 4:
        return None

    perimeter = float(cv2.arcLength(points.reshape(-1, 1, 2), True))
    if perimeter <= 0:
        return None

    for epsilon_factor in (0.02, 0.03, 0.04, 0.05, 0.08):
        approx = cv2.approxPolyDP(
            points.reshape(-1, 1, 2),
            epsilon_factor * perimeter,
            True,
        )
        if len(approx) == 4:
            return approx.reshape(4, 2).astype(np.float32)

    # Fall back to the minimum-area rectangle, which always yields four
    # corners, when the contour is too irregular for polygon approximation.
    rectangle = cv2.minAreaRect(points.reshape(-1, 1, 2))
    corners = cv2.boxPoints(rectangle).astype(np.float32)
    return corners if corners.shape == (4, 2) else None


def correct_perspective(
    image: np.ndarray,
    contour: np.ndarray | None = None,
    points: object | None = None,
    dst_size: tuple[int, int] | None = None,
) -> np.ndarray:
    """Warp a plate region to a frontal, axis-aligned view.

    The four source corners are taken from ``points`` when provided, otherwise
    they are estimated from ``contour`` with ``cv2.approxPolyDP`` (falling back
    to a minimum-area rectangle). The source is then warped to a rectangle
    whose size is inferred from the corner distances, unless ``dst_size`` is
    given. If four valid corners cannot be estimated, a copy of the original
    image is returned so callers can keep processing safely.

    Args:
        image (np.ndarray): Source image (grayscale or color).
        contour (np.ndarray | None): Contour surrounding the plate.
        points (object | None): Explicit four ``(x, y)`` source points. Takes
            precedence over ``contour``.
        dst_size (tuple[int, int] | None): Optional ``(width, height)`` of the
            output image.

    Returns:
        np.ndarray: The warped plate, or a copy of ``image`` when correction
        could not be applied.

    Raises:
        ValueError: If the image, points, contour or ``dst_size`` is invalid.
    """
    validate_image(image)

    if dst_size is not None:
        if (
            not isinstance(dst_size, (tuple, list))
            or len(dst_size) != 2
            or not all(
                isinstance(value, (int, float))
                and not isinstance(value, bool)
                and value > 1
                for value in dst_size
            )
        ):
            raise ValueError(
                "dst_size must be a (width, height) pair of numbers > 1, "
                f"got {dst_size!r}."
            )
        output_width, output_height = (int(round(float(value))) for value in dst_size)
    else:
        output_width = output_height = 0

    if points is not None:
        source = _validate_points(points)
    elif contour is not None:
        source = _quad_from_contour(contour)
    else:
        source = None

    if source is None:
        return image.copy()

    top_left, top_right, bottom_right, bottom_left = _order_points(source)

    if output_width == 0 or output_height == 0:
        width_top = float(np.linalg.norm(top_right - top_left))
        width_bottom = float(np.linalg.norm(bottom_right - bottom_left))
        height_left = float(np.linalg.norm(bottom_left - top_left))
        height_right = float(np.linalg.norm(bottom_right - top_right))
        output_width = int(round(max(width_top, width_bottom)))
        output_height = int(round(max(height_left, height_right)))

    if output_width < 2 or output_height < 2:
        return image.copy()

    destination = np.array(
        [
            [0, 0],
            [output_width - 1, 0],
            [output_width - 1, output_height - 1],
            [0, output_height - 1],
        ],
        dtype=np.float32,
    )

    matrix = cv2.getPerspectiveTransform(
        np.array(
            [top_left, top_right, bottom_right, bottom_left],
            dtype=np.float32,
        ),
        destination,
    )
    warped = cv2.warpPerspective(image, matrix, (output_width, output_height))

    if warped is None or getattr(warped, "size", 0) == 0:
        return image.copy()
    return warped


def _bgr_canvas(image: np.ndarray) -> np.ndarray:
    """Return a writable BGR copy of a grayscale or color image."""
    if image.ndim == 2:
        return cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
    return image.copy()


def _draw_box(
    canvas: np.ndarray,
    box: dict[str, int | float],
) -> None:
    """Draw one green bounding box on ``canvas`` in place."""
    x = int(box["x"])
    y = int(box["y"])
    w = int(box["w"])
    h = int(box["h"])
    cv2.rectangle(canvas, (x, y), (x + w, y + h), (0, 255, 0), 2)


def _draw_boxes(
    image: np.ndarray,
    boxes: list[dict[str, int | float]],
) -> np.ndarray:
    """Return a BGR copy of ``image`` with the bounding boxes drawn."""
    canvas = _bgr_canvas(image)
    for box in boxes:
        _draw_box(canvas, box)
    return canvas


def _bbox_iou(
    left: tuple[int, int, int, int] | dict[str, int | float],
    right: tuple[int, int, int, int] | dict[str, int | float],
) -> float:
    """Return IoU between two ``(x, y, w, h)`` boxes."""
    lx, ly, lw, lh = _bbox_to_xywh(left)
    rx, ry, rw, rh = _bbox_to_xywh(right)
    x0 = max(lx, rx)
    y0 = max(ly, ry)
    x1 = min(lx + lw, rx + rw)
    y1 = min(ly + lh, ry + rh)
    inter = max(0, x1 - x0) * max(0, y1 - y0)
    union = lw * lh + rw * rh - inter
    return float(inter / union) if union > 0 else 0.0


def _candidate_base_score(
    *,
    area: float,
    width: int,
    height: int,
    image_shape: tuple[int, ...],
    aspect_ratio_range: tuple[float, float],
    strict_gates: bool = True,
) -> dict[str, float] | None:
    """Compute geometric priors for a plate candidate.

    When ``strict_gates`` is False, only impossible geometry is rejected.
    """
    image_height, image_width = float(image_shape[0]), float(image_shape[1])
    image_area = image_height * image_width
    if width <= 0 or height <= 0 or image_area <= 0:
        return None

    aspect_ratio = float(width) / float(height)
    min_ratio, max_ratio = (float(value) for value in aspect_ratio_range)
    if strict_gates and not min_ratio <= aspect_ratio <= max_ratio:
        return None

    rectangularity = float(area) / float(width * height)
    relative_area = float(area) / image_area
    if strict_gates:
        if not 0.0003 <= relative_area <= 0.35:
            return None
    else:
        if not 0.00005 <= relative_area <= 0.95:
            return None

    target_ratio = min(max(4.0, min_ratio), max_ratio)
    aspect_score = float(np.exp(-0.5 * ((aspect_ratio - target_ratio) / 1.2) ** 2))
    target_relative_area = 0.01
    area_score = float(
        np.exp(
            -0.5
            * (
                (np.log(max(relative_area, 1e-9)) - np.log(target_relative_area))
                / 1.2
            )
            ** 2
        )
    )
    return {
        "aspect_ratio": aspect_ratio,
        "relative_area": relative_area,
        "rectangularity": rectangularity,
        "aspect_score": aspect_score,
        "area_score": area_score,
    }


def _edge_contrast_score(
    image: np.ndarray,
    bbox: dict[str, int],
) -> float:
    """Score horizontal border strength and brightness contrast for a bbox."""
    gray = to_grayscale(image)
    x, y, w, h = _bbox_to_xywh(bbox)
    height, width = gray.shape[:2]
    x0, y0 = max(0, x), max(0, y)
    x1, y1 = min(width, x + w), min(height, y + h)
    if x1 - x0 < 10 or y1 - y0 < 6:
        return 0.0

    roi = gray[y0:y1, x0:x1]
    grad_y = np.abs(cv2.Sobel(roi, cv2.CV_32F, 0, 1, ksize=3))
    band = max(2, int(0.10 * roi.shape[0]))
    top = float(grad_y[:band, :].mean()) if band < roi.shape[0] else 0.0
    bottom = float(grad_y[-band:, :].mean()) if band < roi.shape[0] else 0.0
    core = float(grad_y[band:-band, :].mean()) if roi.shape[0] > 2 * band else float(grad_y.mean())
    edge_ratio = (top + bottom) / (2.0 * core + 1e-3)
    edge_score = min(1.0, max(0.0, (edge_ratio - 0.8) / 2.0))

    inner = float(roi.mean())
    pad = max(3, int(0.25 * roi.shape[0]))
    ox0, oy0 = max(0, y0 - pad), max(0, x0 - pad)
    ox1, oy1 = min(height, y1 + pad), min(width, x1 + pad)
    outer = gray[oy0:oy1, ox0:ox1]
    outer_mean = float(outer.mean()) if outer.size else inner
    bright_score = min(1.0, max(0.0, (inner - outer_mean) / 40.0 + 0.5))
    return 0.6 * edge_score + 0.4 * bright_score


def _vertical_edge_density_score(image: np.ndarray, bbox: dict[str, int]) -> float:
    """Measure vertical edge density inside a bbox (text/plate strokes)."""
    gray = to_grayscale(image)
    x, y, w, h = _bbox_to_xywh(bbox)
    h_img, w_img = gray.shape[:2]
    x0, y0 = max(0, x), max(0, y)
    x1, y1 = min(w_img, x + w), min(h_img, y + h)
    roi = gray[y0:y1, x0:x1]
    if roi.size == 0 or roi.shape[0] < 8 or roi.shape[1] < 16:
        return 0.0
    gx = np.abs(cv2.Sobel(roi, cv2.CV_32F, 1, 0, ksize=3))
    # Normalize by local max to be scale-invariant across exposures.
    denom = float(np.percentile(gx, 95)) + 1e-3
    strong = gx > max(20.0, 0.35 * denom)
    density = float(strong.mean())
    # Typical plate text has moderate vertical-edge density; too little/too much is bad.
    return float(np.exp(-0.5 * ((density - 0.10) / 0.06) ** 2))


def _internal_contrast_score(image: np.ndarray, bbox: dict[str, int]) -> float:
    """Reward bboxes whose interior has text-like contrast."""
    gray = to_grayscale(image)
    x, y, w, h = _bbox_to_xywh(bbox)
    h_img, w_img = gray.shape[:2]
    x0, y0 = max(0, x), max(0, y)
    x1, y1 = min(w_img, x + w), min(h_img, y + h)
    roi = gray[y0:y1, x0:x1]
    if roi.size == 0:
        return 0.0
    std = float(roi.std())
    # Otsu spread: bimodal (dark text / light plate) gives larger class separation.
    blur = cv2.GaussianBlur(roi, (3, 3), 0)
    _thr, otsu = cv2.threshold(blur, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    fg = float((otsu > 0).mean())
    fg_score = float(np.exp(-0.5 * ((fg - 0.35) / 0.20) ** 2))
    std_score = min(1.0, std / 45.0)
    return 0.5 * std_score + 0.5 * fg_score


def _char_cue_score(image: np.ndarray, bbox: dict[str, int]) -> float:
    """Estimate whether a bbox contains plate-like character components."""
    gray = to_grayscale(image)
    x, y, w, h = _bbox_to_xywh(bbox)
    height, width = gray.shape[:2]
    x0, y0 = max(0, x), max(0, y)
    x1, y1 = min(width, x + w), min(height, y + h)
    if x1 - x0 < 20 or y1 - y0 < 8:
        return 0.0

    crop = gray[y0:y1, x0:x1]
    target_height = 64
    scale = target_height / float(crop.shape[0])
    resized = cv2.resize(
        crop,
        (max(20, int(round(crop.shape[1] * scale))), target_height),
        interpolation=cv2.INTER_CUBIC,
    )
    resized = cv2.GaussianBlur(resized, (3, 3), 0)
    binary = cv2.adaptiveThreshold(
        resized,
        255,
        cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        cv2.THRESH_BINARY_INV,
        25,
        10,
    )
    binary = cv2.morphologyEx(binary, cv2.MORPH_OPEN, np.ones((2, 2), np.uint8), iterations=1)
    contours = list(cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[-2])

    count = 0
    crop_h, crop_w = resized.shape[:2]
    for contour in contours:
        cx, cy, cw, ch = cv2.boundingRect(contour)
        if ch < 0.30 * crop_h or ch > 0.98 * crop_h:
            continue
        if cw < 0.015 * crop_w or cw > 0.35 * crop_w:
            continue
        if cw / float(max(ch, 1)) > 1.3:
            continue
        fill = cv2.contourArea(contour) / float(max(cw * ch, 1))
        if fill < 0.12:
            continue
        count += 1

    if 4 <= count <= 9:
        return 1.0
    if count in {3, 10}:
        return 0.6
    if count in {2, 11}:
        return 0.25
    return 0.0


def draw_plate_bbox(
    image: np.ndarray,
    bbox: tuple[int, int, int, int] | None,
) -> np.ndarray:
    """Return a BGR copy of ``image`` with the plate bbox drawn.

    Args:
        image (np.ndarray): Source image (grayscale or color).
        bbox (tuple[int, int, int, int] | None): Plate box as ``(x, y, w, h)``,
            or ``None`` to return the image without a box.

    Returns:
        np.ndarray: BGR copy with the plate bbox drawn when available.

    Raises:
        ValueError: If the image or the bbox is invalid.
    """
    validate_image(image)
    canvas = _bgr_canvas(image)
    if bbox is not None:
        if len(bbox) != 4:
            raise ValueError(f"bbox must contain four values, got {bbox!r}.")
        _draw_box(canvas, {"x": bbox[0], "y": bbox[1], "w": bbox[2], "h": bbox[3]})
    return canvas


def _expand_bbox(
    bbox: dict[str, int],
    image_shape: tuple[int, ...],
    margin_ratio: float = 0.03,
) -> dict[str, int]:
    """Expand a bbox by a small margin and clamp to image bounds."""
    x, y, w, h = _bbox_to_xywh(bbox)
    img_h, img_w = int(image_shape[0]), int(image_shape[1])
    mx = int(round(w * float(margin_ratio)))
    my = int(round(h * float(margin_ratio)))
    x0 = max(0, x - mx)
    y0 = max(0, y - my)
    x1 = min(img_w, x + w + mx)
    y1 = min(img_h, y + h + my)
    if x1 <= x0 or y1 <= y0:
        return {"x": x, "y": y, "w": w, "h": h}
    return {"x": x0, "y": y0, "w": x1 - x0, "h": y1 - y0}


def detect_license_plate(
    image: np.ndarray,
    *,
    binarize_method: str = "otsu",
    block_size: int = 11,
    c: float = 2,
    min_contour_area: float = 500,
    canny_threshold1: float = 100,
    canny_threshold2: float = 200,
    min_plate_area: float = 500,
    aspect_ratio_range: tuple[float, float] = (1.2, 6.8),
    min_rectangularity: float = 0.25,
    min_score: float = 0.0,
    plate_padding: int = 0,
    apply_perspective: bool = True,
    bbox_margin_ratio: float = 0.03,
) -> dict[str, object]:
    """Run the Phase 2 pipeline and return the detected plate contract.

    Args:
        image (np.ndarray): Preprocessed grayscale image.
        binarize_method (str): Thresholding method passed to ``binarize_image``.
        block_size (int): Adaptive threshold block size.
        c (float): Adaptive threshold constant.
        min_contour_area (float): Minimum area for debug bounding boxes.
        canny_threshold1 (float): Lower Canny threshold.
        canny_threshold2 (float): Upper Canny threshold.
        min_plate_area (float): Minimum absolute candidate area. The effective
            floor also includes a small fraction of the image area.
        aspect_ratio_range (tuple[float, float]): Accepted width/height range.
        min_rectangularity (float): Minimum contour/bbox area ratio.
        min_score (float): Minimum score for the top candidate to be accepted.
            Use 0.0 to keep legacy "always pick best candidate" behavior.
        plate_padding (int): Padding around the saved plate crop.
        apply_perspective (bool): Whether to attempt perspective correction.
        bbox_margin_ratio (float): Extra margin (ratio of bbox size) added to
            the selected bbox before cropping, then clamped to image bounds.

    Returns:
        dict[str, object]: Result with ``found``, ``bbox`` as ``(x, y, w, h)``
        or ``None``, ``corners``, ``plate_crop``, ``plate_warped``,
        ``threshold``, ``score``, ``candidate_count`` and ``stages``.
    """
    validate_image(image)
    if not isinstance(apply_perspective, bool):
        raise ValueError(
            "apply_perspective must be a boolean, got "
            f"{type(apply_perspective).__name__}."
        )
    if not isinstance(min_score, (int, float)) or isinstance(min_score, bool) or not 0 <= float(min_score) <= 1:
        raise ValueError(f"min_score must be a number within [0, 1], got {min_score!r}.")

    gray = to_grayscale(image)
    stages: dict[str, np.ndarray] = {"preprocessed": gray}
    stages["sobel"] = apply_sobel_x(gray)
    stages["blackhat"] = apply_blackhat(gray)

    feature_source = stages["blackhat"]
    stages["edges"] = detect_edges(
        feature_source,
        method="canny",
        canny_threshold1=canny_threshold1,
        canny_threshold2=canny_threshold2,
    )
    binary, threshold = binarize_image(
        feature_source,
        method=binarize_method,
        block_size=block_size,
        c=c,
    )
    stages["binary"] = binary

    candidates = generate_plate_candidates(
        gray,
        min_plate_area=min_plate_area,
        aspect_ratio_range=aspect_ratio_range,
        min_rectangularity=min_rectangularity,
        strict_gates=True,
    )
    legacy_candidates = _legacy_plate_candidates(
        gray,
        min_plate_area=min_plate_area,
        aspect_ratio_range=aspect_ratio_range,
        min_rectangularity=min_rectangularity,
    )
    # Union: keep legacy-accepted candidates, rank by new score only.
    merged = list(candidates) + list(legacy_candidates)
    merged.sort(key=lambda item: float(item.get("score", 0.0)), reverse=True)
    deduped: list[dict[str, object]] = []
    for cand in merged:
        dup = False
        for i, other in enumerate(deduped):
            if _bbox_iou(cand["bbox"], other["bbox"]) >= 0.45:
                dup = True
                # Prefer accepted legacy route on tie-equivalence, else higher score.
                if bool(cand.get("legacy_accepted")) and not bool(other.get("legacy_accepted")):
                    deduped[i] = cand
                elif float(cand.get("score", 0.0)) > float(other.get("score", 0.0)):
                    deduped[i] = cand
                break
        if not dup:
            deduped.append(cand)
    candidates = deduped

    boxes = [
        {
            "x": c["bbox"]["x"],
            "y": c["bbox"]["y"],
            "w": c["bbox"]["w"],
            "h": c["bbox"]["h"],
            "area": c.get("area", c["bbox"]["w"] * c["bbox"]["h"]),
        }
        for c in candidates[:10]
    ]
    if not boxes:
        contours = find_contours(binary)
        boxes = get_bounding_boxes(contours, min_area=min_contour_area)
    stages["contours"] = _draw_boxes(gray, boxes)

    def _content_ok(cand: dict[str, object], *, strict: bool) -> bool:
        char_score = float(cand.get("char_score", 0.0) or 0.0)
        vdens = float(cand.get("vertical_edge_density", 0.0) or 0.0)
        dark_pen = float(cand.get("dark_frame_penalty", 0.0) or 0.0)
        contrast = float(cand.get("contrast_score", 0.0) or 0.0)
        edge = float(cand.get("edge_score", 0.0) or 0.0)
        hard_reject = bool(cand.get("hard_reject_empty_frame", False))
        if hard_reject:
            return False
        if char_score < (0.06 if strict else 0.08) and vdens < 0.10:
            return False
        if dark_pen >= 0.22 and char_score < 0.12:
            return False
        if contrast < 0.08 and char_score < 0.10:
            return False
        # black border / trim: strong edges but no text evidence
        if edge > 0.45 and char_score < 0.05 and vdens < 0.08:
            return False
        return True

    candidate = None
    selection_reason = "no_candidate"
    if candidates:
        # Prefer candidates with text-like content; legacy is fallback, not authority.
        content_candidates = [c for c in candidates if _content_ok(c, strict=not bool(c.get("legacy_accepted")))]
        legacy = [c for c in candidates if bool(c.get("legacy_accepted")) and _content_ok(c, strict=False)]
        # If strict filtering removed everything, keep non-hard-reject candidates by score.
        relaxed = [c for c in candidates if not bool(c.get("hard_reject_empty_frame", False))]
        ranked = content_candidates if content_candidates else []
        if ranked:
            top = ranked[0]
            if float(top.get("score", 0.0)) >= float(min_score):
                candidate = top
                selection_reason = "legacy_accepted_ranked" if bool(top.get("legacy_accepted")) else "score_accepted"
        if candidate is None and legacy:
            # last resort: keep a legacy candidate only if score is decent
            top_legacy = max(legacy, key=lambda c: (float(c.get("char_score", 0.0) or 0.0), float(c.get("score", 0.0) or 0.0)))
            if float(top_legacy.get("score", 0.0)) >= max(float(min_score), 0.20):
                candidate = top_legacy
                selection_reason = "legacy_accepted_ranked"
        if candidate is None and relaxed:
            top_relaxed = max(relaxed, key=lambda c: (float(c.get("char_score", 0.0) or 0.0), float(c.get("vertical_edge_density", 0.0) or 0.0), float(c.get("score", 0.0) or 0.0)))
            # accept only if there is some text/edge evidence
            if float(top_relaxed.get("char_score", 0.0) or 0.0) >= 0.05 or float(top_relaxed.get("vertical_edge_density", 0.0) or 0.0) >= 0.10:
                if float(top_relaxed.get("score", 0.0)) >= float(min_score):
                    candidate = top_relaxed
                    selection_reason = "relaxed_content_ranked"

    score = float(candidate.get("score", 0.0)) if candidate is not None else 0.0
    accepted = candidate is not None

    result: dict[str, object] = {
        "found": accepted,
        "bbox": None,
        "corners": None,
        "plate_crop": None,
        "plate_warped": None,
        "threshold": threshold,
        "score": score,
        "candidate_count": len(candidates),
        "selection_reason": selection_reason,
        "used_legacy_fallback": bool(candidate.get("legacy_accepted")) if candidate else False,
        "stages": stages,
    }
    if not accepted or candidate is None:
        return result

    bbox = _expand_bbox(candidate["bbox"], gray.shape, margin_ratio=float(bbox_margin_ratio))
    candidate["bbox_expanded"] = bbox
    result["bbox"] = (
        int(bbox["x"]),
        int(bbox["y"]),
        int(bbox["w"]),
        int(bbox["h"]),
    )
    result["plate_crop"] = crop_region(
        gray,
        bbox,
        padding=plate_padding,
    )

    corners = _quad_from_contour(candidate["contour"])
    if corners is not None:
        result["corners"] = corners.tolist()

    if apply_perspective:
        warped = correct_perspective(gray, contour=candidate["contour"])
        if warped.shape[:2] != gray.shape[:2]:
            result["plate_warped"] = warped

    return result
