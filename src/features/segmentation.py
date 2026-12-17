"""Character segmentation utilities for license plate crops.

This module contains preprocessing helpers used before/for character
segmentation on cropped license plate images.
"""

from __future__ import annotations

import cv2
import numpy as np

from .preprocessing import apply_clahe, to_grayscale, validate_image


def _odd_int(value: int, minimum: int = 3) -> int:
    """Return an odd integer >= minimum."""
    value = int(value)
    if value < minimum:
        value = minimum
    if value % 2 == 0:
        value += 1
    return value


def enhance_contrast_for_segmentation(
    image: np.ndarray,
    method: str = "clahe",
    clip_limit: float = 2.0,
    tile_grid_size: tuple[int, int] = (8, 8),
) -> np.ndarray:
    """Enhance contrast on a license-plate crop before binarization.

    The function converts the input to grayscale and applies a contrast
    enhancement method suited for small plate crops. This helps separate
    character strokes from the background under uneven illumination.
    """
    gray = to_grayscale(image)

    if not isinstance(method, str):
        raise ValueError(f"method must be a string, got {type(method).__name__}.")

    method_norm = method.strip().lower()

    if method_norm == "clahe":
        # For very small plate crops, keep CLAHE tiles <= image size.
        h, w = gray.shape[:2]
        grid_x = min(max(int(tile_grid_size[0]), 1), max(w, 1))
        grid_y = min(max(int(tile_grid_size[1]), 1), max(h, 1))
        enhanced = apply_clahe(
            gray,
            clip_limit=clip_limit,
            tile_grid_size=(grid_x, grid_y),
        )
    elif method_norm == "normalize":
        min_val = int(gray.min())
        max_val = int(gray.max())
        if min_val == max_val:
            enhanced = gray.copy()
        else:
            enhanced = cv2.normalize(gray, None, alpha=0, beta=255, norm_type=cv2.NORM_MINMAX)
    else:
        raise ValueError(
            f"Unsupported method {method!r}. Supported methods: 'clahe', 'normalize'."
        )

    if enhanced.dtype != np.uint8:
        enhanced = np.clip(enhanced, 0, 255).astype(np.uint8)
    if enhanced.ndim != 2:
        enhanced = to_grayscale(enhanced)
    return enhanced


def binarize_characters(
    image: np.ndarray,
    method: str = "otsu",
    invert: bool = False,
    block_size: int = 15,
    c: float = 5,
) -> np.ndarray:
    """Binarize a plate crop to separate characters from the background.

    Method selection criteria:
    - ``"otsu"``: preferred for fairly uniform illumination / bimodal histogram.
      Uses one global threshold.
    - ``"adaptive_gaussian"`` / ``"adaptive_mean"``: preferred for uneven
      illumination, shadows or glare because thresholds are local.
      ``adaptive_gaussian`` is usually smoother on noisy crops.
    """
    gray = to_grayscale(image)

    if not isinstance(method, str):
        raise ValueError(f"method must be a string, got {type(method).__name__}.")
    if not isinstance(invert, bool):
        raise ValueError(f"invert must be a boolean, got {type(invert).__name__}.")
    if not isinstance(block_size, int) or isinstance(block_size, bool):
        raise ValueError(f"block_size must be an integer >= 3, got {block_size!r}.")
    if block_size < 3 or block_size % 2 != 1:
        raise ValueError(f"block_size must be an odd integer >= 3, got {block_size!r}.")
    if not isinstance(c, (int, float)) or isinstance(c, bool):
        raise ValueError(f"c must be a number, got {c!r}.")

    method_norm = method.strip().lower()
    thresh_type = cv2.THRESH_BINARY_INV if invert else cv2.THRESH_BINARY

    if method_norm == "otsu":
        _, binary = cv2.threshold(gray, 0, 255, thresh_type | cv2.THRESH_OTSU)
    elif method_norm in {"adaptive_gaussian", "adaptive_mean"}:
        h, w = gray.shape[:2]
        max_block = min(h, w)
        if max_block % 2 == 0:
            max_block -= 1
        if max_block < 3:
            _, binary = cv2.threshold(gray, 0, 255, thresh_type | cv2.THRESH_OTSU)
        else:
            effective_block_size = min(block_size, max_block)
            if effective_block_size % 2 == 0:
                effective_block_size -= 1
            effective_block_size = max(effective_block_size, 3)
            adaptive_method = (
                cv2.ADAPTIVE_THRESH_GAUSSIAN_C
                if method_norm == "adaptive_gaussian"
                else cv2.ADAPTIVE_THRESH_MEAN_C
            )
            binary = cv2.adaptiveThreshold(
                gray,
                255,
                adaptive_method,
                thresh_type,
                effective_block_size,
                float(c),
            )
    else:
        raise ValueError(
            "Unsupported method "
            f"{method!r}. Supported methods: 'otsu', 'adaptive_gaussian', 'adaptive_mean'."
        )

    if binary.dtype != np.uint8:
        binary = np.clip(binary, 0, 255).astype(np.uint8)
    binary = np.where(binary > 0, 255, 0).astype(np.uint8)
    return binary


def _extract_component_bbox_and_area(component: object) -> tuple[tuple[int, int, int, int], float]:
    """Extract ``(x, y, w, h)`` and area from a component representation."""
    if isinstance(component, dict):
        if "bbox" in component:
            bbox = component["bbox"]
        elif "rect" in component:
            bbox = component["rect"]
        elif all(k in component for k in ("x", "y", "w", "h")):
            bbox = (component["x"], component["y"], component["w"], component["h"])
        elif "contour" in component:
            x, y, w, h = cv2.boundingRect(np.asarray(component["contour"]))
            bbox = (x, y, w, h)
        else:
            raise ValueError(
                "Component dict must contain 'bbox', 'rect', 'x/y/w/h', or 'contour'."
            )
        bbox_arr = np.asarray(bbox).reshape(-1)
        if bbox_arr.size != 4:
            raise ValueError(f"Component bbox must have 4 values, got {bbox!r}.")
        x, y, w, h = (int(v) for v in bbox_arr.tolist())
        area = float(component.get("area", float(w * h)))
        return (x, y, w, h), area

    arr = np.asarray(component)
    if arr.ndim >= 2:
        x, y, w, h = cv2.boundingRect(arr)
        return (int(x), int(y), int(w), int(h)), float(int(w) * int(h))

    flat = arr.reshape(-1)
    if flat.size == 4:
        x, y, w, h = (int(v) for v in flat.tolist())
        return (x, y, w, h), float(w * h)
    if flat.size >= 5:
        x, y, w, h, area = (float(v) for v in flat.tolist()[:5])
        return (int(x), int(y), int(w), int(h)), float(area)

    raise ValueError("Unsupported component format. Expected a bbox/contour/stats structure.")


def _touches_border(bbox: tuple[int, int, int, int], image_shape: tuple[int, ...], margin: int = 1) -> bool:
    """Return True when a bbox touches the image border within a margin."""
    x, y, w, h = (int(v) for v in bbox)
    img_h, img_w = int(image_shape[0]), int(image_shape[1])
    m = max(0, int(margin))
    return x <= m or y <= m or (x + w) >= (img_w - m) or (y + h) >= (img_h - m)


def filter_character_components(
    components: list[object] | tuple[object, ...],
    image_shape: tuple[int, ...],
    min_area: int = 0,
    max_area_ratio: float = 0.35,
    min_aspect_ratio: float = 0.08,
    max_aspect_ratio: float = 1.1,
    min_height_ratio: float = 0.30,
    max_height_ratio: float = 0.96,
    min_area_ratio: float = 0.002,
    reject_border_touching: bool = True,
    border_margin: int = 1,
    return_rejected: bool = False,
) -> list[object] | tuple[list[object], list[dict[str, object]]]:
    """Filter connected components/geometric candidates likely to be characters.

    Uses only geometry: relative/absolute area, aspect ratio, relative height,
    image bounds and optional border-touch rejection.
    """
    if not isinstance(components, (list, tuple)):
        raise ValueError(f"components must be a list or tuple, got {type(components).__name__}.")
    if not isinstance(image_shape, (tuple, list)) or len(image_shape) < 2:
        raise ValueError(f"image_shape must be a tuple/list with at least (H, W), got {image_shape!r}.")

    try:
        img_h = int(image_shape[0])
        img_w = int(image_shape[1])
    except (TypeError, ValueError) as exc:
        raise ValueError(f"image_shape values must be integers, got {image_shape!r}.") from exc
    if img_h <= 0 or img_w <= 0:
        raise ValueError(f"image_shape height/width must be > 0, got {image_shape!r}.")

    if not isinstance(min_area, int) or isinstance(min_area, bool) or min_area < 0:
        raise ValueError(f"min_area must be an integer >= 0, got {min_area!r}.")
    for name, value in (("max_area_ratio", max_area_ratio), ("min_area_ratio", min_area_ratio)):
        if not isinstance(value, (int, float)) or isinstance(value, bool) or not (0 < float(value) <= 1.0):
            raise ValueError(f"{name} must be a number in (0, 1], got {value!r}.")
    for name, value in (
        ("min_aspect_ratio", min_aspect_ratio),
        ("max_aspect_ratio", max_aspect_ratio),
        ("min_height_ratio", min_height_ratio),
        ("max_height_ratio", max_height_ratio),
    ):
        if not isinstance(value, (int, float)) or isinstance(value, bool) or float(value) <= 0:
            raise ValueError(f"{name} must be a positive number, got {value!r}.")
    if float(min_aspect_ratio) > float(max_aspect_ratio):
        raise ValueError("min_aspect_ratio cannot be greater than max_aspect_ratio.")
    if float(min_height_ratio) > float(max_height_ratio):
        raise ValueError("min_height_ratio cannot be greater than max_height_ratio.")
    if not isinstance(return_rejected, bool):
        raise ValueError(f"return_rejected must be a boolean, got {type(return_rejected).__name__}.")
    if not isinstance(reject_border_touching, bool):
        raise ValueError(f"reject_border_touching must be a boolean, got {type(reject_border_touching).__name__}.")
    if not isinstance(border_margin, int) or isinstance(border_margin, bool) or border_margin < 0:
        raise ValueError(f"border_margin must be an integer >= 0, got {border_margin!r}.")

    image_area = float(img_h * img_w)
    max_area = float(max_area_ratio) * image_area
    effective_min_area = max(float(min_area), float(min_area_ratio) * image_area)

    # Adapt thresholds for small/variable crops (preprocessed plates can be tiny).
    adaptive_min_h = float(min_height_ratio)
    adaptive_min_area = float(effective_min_area)
    adaptive_border_margin = int(border_margin)
    if image_area < 25000:
        adaptive_min_h = min(adaptive_min_h, 0.20)
        adaptive_min_area = min(adaptive_min_area, max(6.0, 0.0015 * image_area))
        adaptive_border_margin = min(adaptive_border_margin, 1)
    if image_area < 12000:
        adaptive_min_h = min(adaptive_min_h, 0.16)
        adaptive_min_area = min(adaptive_min_area, max(4.0, 0.0012 * image_area))
    if image_area < 6000:
        adaptive_min_h = min(adaptive_min_h, 0.12)
        adaptive_min_area = min(adaptive_min_area, max(3.0, 0.0010 * image_area))
        adaptive_border_margin = 0

    kept: list[object] = []
    rejected: list[dict[str, object]] = []

    for index, component in enumerate(components):
        try:
            (x, y, w, h), area = _extract_component_bbox_and_area(component)
        except (ValueError, TypeError) as exc:
            rejected.append({"component": component, "bbox": None, "reason": f"invalid_component:{exc}", "index": index})
            continue

        aspect_ratio = (float(w) / float(h)) if h > 0 else 0.0
        height_ratio = (float(h) / float(img_h)) if img_h > 0 else 0.0

        reasons: list[str] = []
        if w <= 0 or h <= 0:
            reasons.append("non_positive_size")
        if x < 0 or y < 0 or x + w > img_w or y + h > img_h:
            reasons.append("out_of_bounds")
        if area < adaptive_min_area:
            reasons.append("area_too_small")
        if area > max_area:
            reasons.append("area_too_large")
        if w > img_w or h > img_h:
            reasons.append("size_exceeds_image")

        touches = _touches_border((x, y, w, h), image_shape, adaptive_border_margin)
        if reject_border_touching and touches:
            # Smart border rule: keep char-sized components touching the edge
            # (often first/last char), reject only frame-like blobs.
            frame_like = (
                area > 0.35 * image_area
                or (height_ratio < 0.18 and aspect_ratio > 2.5)
                or (height_ratio > 0.97 and aspect_ratio > 1.5)
                or ((x <= adaptive_border_margin or (x + w) >= (img_w - adaptive_border_margin)) and aspect_ratio > 1.6 and height_ratio < 0.35)
            )
            char_like_edge = (
                adaptive_min_h <= height_ratio <= float(max_height_ratio)
                and float(min_aspect_ratio) <= aspect_ratio <= float(max_aspect_ratio)
                and area >= adaptive_min_area
            )
            if frame_like or not char_like_edge:
                reasons.append("touches_border_frame")
            # else: keep (likely first/last character clipped by crop)

        if h > 0 and (aspect_ratio < float(min_aspect_ratio) or aspect_ratio > float(max_aspect_ratio)):
            reasons.append("aspect_ratio_out_of_range")

        if h > 0 and (height_ratio < adaptive_min_h or height_ratio > float(max_height_ratio)):
            reasons.append("height_ratio_out_of_range")

        if reasons:
            rejected.append(
                {
                    "component": component,
                    "bbox": (x, y, w, h),
                    "area": float(area),
                    "aspect_ratio": aspect_ratio,
                    "height_ratio": height_ratio,
                    "reason": ",".join(reasons),
                    "index": index,
                }
            )
        else:
            kept.append(component)

    if return_rejected:
        return kept, rejected
    return kept


def _component_sort_key(component: object, index: int) -> tuple[int, int, int]:
    """Return a left-to-right sort key for a component."""
    (x, y, _w, _h), _area = _extract_component_bbox_and_area(component)
    return (int(x), int(y), int(index))


def sort_components_left_to_right(components: list[object] | tuple[object, ...]) -> list[object]:
    """Sort character-like components from left to right."""
    if not isinstance(components, (list, tuple)):
        raise ValueError(f"components must be a list or tuple, got {type(components).__name__}.")
    indexed = list(enumerate(components))
    try:
        indexed.sort(key=lambda pair: _component_sort_key(pair[1], pair[0]))
    except (ValueError, TypeError) as exc:
        raise ValueError(f"Could not sort components: {exc}") from exc
    return [component for _idx, component in indexed]


def extract_character_crops(
    image: np.ndarray,
    components: list[object] | tuple[object, ...],
    padding: int = 2,
) -> list[dict[str, object]]:
    """Extract ordered character crops from a plate image."""
    validate_image(image, name="image")
    if not isinstance(padding, int) or isinstance(padding, bool) or padding < 0:
        raise ValueError(f"padding must be an integer >= 0, got {padding!r}.")

    ordered = sort_components_left_to_right(components)
    img_h, img_w = image.shape[:2]
    crops: list[dict[str, object]] = []

    for component in ordered:
        (x, y, w, h), area = _extract_component_bbox_and_area(component)
        x1 = max(0, int(x) - padding)
        y1 = max(0, int(y) - padding)
        x2 = min(int(img_w), int(x + w) + padding)
        y2 = min(int(img_h), int(y + h) + padding)
        if x2 <= x1 or y2 <= y1:
            continue
        crop = image[y1:y2, x1:x2].copy()
        centroid = (float(x) + (float(w) / 2.0), float(y) + (float(h) / 2.0))
        label_id = None
        if isinstance(component, dict):
            for key in ("label_id", "label", "id"):
                if key in component:
                    label_id = component[key]
                    break
        crops.append(
            {
                "bbox": (int(x), int(y), int(w), int(h)),
                "crop": crop,
                "centroid": centroid,
                "area": float(area),
                "label_id": label_id,
            }
        )
    return crops


def _build_labels_visualization(labels: np.ndarray) -> np.ndarray:
    """Create a debug BGR visualization for connected-component labels."""
    labels_arr = np.asarray(labels)
    if labels_arr.ndim != 2:
        labels_arr = labels_arr.squeeze()
    if labels_arr.ndim != 2:
        raise ValueError("labels must be a 2D array for visualization.")

    max_label = int(labels_arr.max()) if labels_arr.size else 0
    if max_label <= 0:
        return np.zeros((labels_arr.shape[0], labels_arr.shape[1], 3), dtype=np.uint8)

    labels_u8 = ((labels_arr.astype(np.int32) * 37) % 256).astype(np.uint8)
    vis = cv2.applyColorMap(labels_u8, cv2.COLORMAP_TURBO)
    vis[labels_arr == 0] = (0, 0, 0)
    return vis


def _clear_border_margin(binary: np.ndarray, margin: int) -> np.ndarray:
    """Zero out a small margin around the crop to remove frame artifacts."""
    if margin <= 0:
        return binary
    h, w = binary.shape[:2]
    m = min(int(margin), h // 2, w // 2)
    if m <= 0:
        return binary
    cleaned = binary.copy()
    cleaned[:m, :] = 0
    cleaned[h - m:, :] = 0
    cleaned[:, :m] = 0
    cleaned[:, w - m:] = 0
    return cleaned


def _components_from_binary(
    binary: np.ndarray,
    *,
    connectivity: int = 8,
    border_margin: int = 1,
) -> tuple[list[dict[str, object]], np.ndarray, np.ndarray, int]:
    """Extract connected components from a binary mask."""
    num_labels, labels, stats, centroids = cv2.connectedComponentsWithStats(binary, connectivity=connectivity)
    components: list[dict[str, object]] = []
    img_h, img_w = binary.shape[:2]
    for label in range(1, int(num_labels)):
        x, y, w, h, area = stats[label]
        bbox = (int(x), int(y), int(w), int(h))
        components.append(
            {
                "label_id": int(label),
                "bbox": bbox,
                "area": float(area),
                "centroid": (float(centroids[label][0]), float(centroids[label][1])),
                "touches_border": _touches_border(bbox, (img_h, img_w), border_margin),
            }
        )
    return components, labels, stats, int(num_labels)


def _polarity_score(
    binary: np.ndarray,
    *,
    border_margin: int,
    min_height_ratio: float,
    max_height_ratio: float,
    min_aspect_ratio: float,
    max_aspect_ratio: float,
    min_area_ratio: float,
    max_area_ratio: float,
) -> tuple[float, dict[str, object]]:
    """Score a binary polarity choice using only crop geometry/statistics."""
    h, w = binary.shape[:2]
    fg = (binary > 0).astype(np.uint8)
    fg_ratio = float(fg.mean())
    margin = max(1, min(int(border_margin), h // 2, w // 2))
    border = np.zeros_like(fg, dtype=bool)
    border[:margin, :] = True
    border[h - margin:, :] = True
    border[:, :margin] = True
    border[:, w - margin:] = True
    border_fg_ratio = float(fg[border].mean()) if border.any() else 0.0

    components, _labels, _stats, num_labels = _components_from_binary(binary, connectivity=8, border_margin=margin)
    plausible = 0
    border_touchers = 0
    huge = 0
    for comp in components:
        x, y, bw, bh = comp["bbox"]
        area = float(comp["area"])
        ar = float(bw) / max(float(bh), 1.0)
        hr = float(bh) / max(float(h), 1.0)
        touches = bool(comp["touches_border"])
        if touches:
            border_touchers += 1
        if area > 0.45 * h * w:
            huge += 1
        is_plausible = (
            (not touches)
            and min_height_ratio <= hr <= max_height_ratio
            and min_aspect_ratio <= ar <= max_aspect_ratio
            and (min_area_ratio * h * w) <= area <= (max_area_ratio * h * w)
        )
        if is_plausible:
            plausible += 1

    score = 0.0
    score += min(plausible, 10) * 2.0
    if 4 <= plausible <= 9:
        score += 4.0
    elif 2 <= plausible <= 10:
        score += 1.5
    score -= border_fg_ratio * 8.0
    score -= border_touchers * 0.5
    score -= huge * 3.0
    score -= abs(fg_ratio - 0.22) * 2.0
    if fg_ratio < 0.01 or fg_ratio > 0.85:
        score -= 4.0

    metrics = {
        "fg_ratio": fg_ratio,
        "border_fg_ratio": border_fg_ratio,
        "plausible_components": plausible,
        "border_touchers": border_touchers,
        "huge_components": huge,
        "num_labels": max(0, num_labels - 1),
    }
    return float(score), metrics


def select_binary_polarity(
    binary: np.ndarray,
    *,
    border_margin: int = 2,
    min_height_ratio: float = 0.20,
    max_height_ratio: float = 0.98,
    min_aspect_ratio: float = 0.08,
    max_aspect_ratio: float = 1.2,
    min_area_ratio: float = 0.001,
    max_area_ratio: float = 0.45,
) -> tuple[np.ndarray, str, dict[str, object]]:
    """Public polarity selector: returns (binary, polarity, info).

    Polarity convention: foreground (character strokes) should be white (255)
    and background black (0). This is the same logic used by segmentation.
    """
    return _select_binary_polarity(
        binary,
        border_margin=border_margin,
        min_height_ratio=min_height_ratio,
        max_height_ratio=max_height_ratio,
        min_aspect_ratio=min_aspect_ratio,
        max_aspect_ratio=max_aspect_ratio,
        min_area_ratio=min_area_ratio,
        max_area_ratio=max_area_ratio,
    )


def _select_binary_polarity(
    binary: np.ndarray,
    *,
    border_margin: int,
    min_height_ratio: float,
    max_height_ratio: float,
    min_aspect_ratio: float,
    max_aspect_ratio: float,
    min_area_ratio: float,
    max_area_ratio: float,
) -> tuple[np.ndarray, str, dict[str, object]]:
    """Choose normal or inverted polarity by objective score."""
    inv = cv2.bitwise_not(binary)
    normal_score, normal_metrics = _polarity_score(
        binary,
        border_margin=border_margin,
        min_height_ratio=min_height_ratio,
        max_height_ratio=max_height_ratio,
        min_aspect_ratio=min_aspect_ratio,
        max_aspect_ratio=max_aspect_ratio,
        min_area_ratio=min_area_ratio,
        max_area_ratio=max_area_ratio,
    )
    inv_score, inv_metrics = _polarity_score(
        inv,
        border_margin=border_margin,
        min_height_ratio=min_height_ratio,
        max_height_ratio=max_height_ratio,
        min_aspect_ratio=min_aspect_ratio,
        max_aspect_ratio=max_aspect_ratio,
        min_area_ratio=min_area_ratio,
        max_area_ratio=max_area_ratio,
    )
    if inv_score > normal_score:
        return inv, "inverted", {
            "selected": "inverted",
            "normal_score": normal_score,
            "inverted_score": inv_score,
            "normal": normal_metrics,
            "inverted": inv_metrics,
        }
    return binary, "normal", {
        "selected": "normal",
        "normal_score": normal_score,
        "inverted_score": inv_score,
        "normal": normal_metrics,
        "inverted": inv_metrics,
    }


def _cluster_components_by_text_line(
    components: list[dict[str, object]],
    image_shape: tuple[int, ...],
    *,
    height_tol: float = 0.40,
    y_tol_ratio: float = 0.45,
) -> tuple[list[dict[str, object]], list[dict[str, object]], dict[str, object]]:
    """Keep dominant horizontal text line(s) using robust medians.

    For two-line plates (evidence from autopsy), group by row when there are two
    clearly separated y-clusters; otherwise keep the dominant line.
    """
    if not components:
        return [], [], {"kept": 0, "rejected": 0, "reason": "empty"}

    heights = np.array([float(c["bbox"][3]) for c in components], dtype=np.float32)
    centers_y = np.array([float(c["bbox"][1]) + float(c["bbox"][3]) / 2.0 for c in components], dtype=np.float32)
    median_h = float(np.median(heights))

    # Detect two-line layout: split into two y clusters if gap is large.
    order = np.argsort(centers_y)
    ys = centers_y[order]
    split_at = None
    if len(ys) >= 6:
        gaps = ys[1:] - ys[:-1]
        gi = int(np.argmax(gaps))
        if float(gaps[gi]) > max(0.9 * median_h, 6.0):
            # two rows
            split_at = gi
    groups = [list(range(len(components)))] if split_at is None else [order[:split_at+1].tolist(), order[split_at+1:].tolist()]

    kept: list[dict[str, object]] = []
    rejected: list[dict[str, object]] = []
    line_infos = []
    for grp in groups:
        grp_comps = [components[i] for i in grp]
        hs = np.array([float(c["bbox"][3]) for c in grp_comps], dtype=np.float32)
        cys = np.array([float(c["bbox"][1]) + float(c["bbox"][3]) / 2.0 for c in grp_comps], dtype=np.float32)
        med_h = float(np.median(hs))
        med_cy = float(np.median(cys))
        mad_h = float(np.median(np.abs(hs - med_h)))
        mad_cy = float(np.median(np.abs(cys - med_cy)))
        h_tol = max(med_h * float(height_tol), mad_h * 1.5, 1.0)
        y_tol = max(med_h * float(y_tol_ratio), mad_cy * 1.5, 1.0)
        line_infos.append({"median_height": med_h, "median_cy": med_cy, "height_tolerance": h_tol, "cy_tolerance": y_tol, "n": len(grp_comps)})
        for comp in grp_comps:
            _x, y, _w, h = comp["bbox"]
            cy = float(y) + float(h) / 2.0
            ok_h = abs(float(h) - med_h) <= h_tol
            ok_y = abs(cy - med_cy) <= y_tol
            if ok_h and ok_y:
                kept.append(comp)
            else:
                rej = dict(comp)
                rej["reason"] = "out_of_text_line"
                rej["median_height"] = med_h
                rej["median_cy"] = med_cy
                rejected.append(rej)

    # If we detected 2 lines but one line is tiny/noisy, keep dominant+second if plausible.
    if split_at is not None and len(groups) == 2:
        # keep both groups' kept components (already done) but ensure ordering by row then x happens later.
        pass

    if not kept:
        return list(components), [], {
            "median_height": median_h,
            "median_cy": float(np.median(centers_y)),
            "kept": len(components),
            "rejected": 0,
            "fallback": "kept_all",
            "lines": line_infos,
        }
    return kept, rejected, {
        "median_height": median_h,
        "median_cy": float(np.median([float(c["bbox"][1]) + float(c["bbox"][3]) / 2.0 for c in kept])),
        "kept": len(kept),
        "rejected": len(rejected),
        "fallback": "",
        "lines": line_infos,
        "two_line": split_at is not None,
    }


def _score_segmentation_attempt(
    characters: list[dict[str, object]],
    image_shape: tuple[int, ...],
    *,
    expected_min: int = 5,
    expected_max: int = 8,
) -> dict[str, float]:
    """Score a segmentation attempt. Higher is better.

    Uses only geometric consistency and a soft count prior. The prior ranks
    attempts only; it never creates/synthesizes crops.
    """
    n = len(characters)
    if n == 0:
        return {"total": -100.0, "count": -20.0, "height": 0.0, "align": 0.0, "spacing": 0.0, "coverage": 0.0}

    heights = np.array([float(c["bbox"][3]) for c in characters], dtype=np.float32)
    widths = np.array([float(c["bbox"][2]) for c in characters], dtype=np.float32)
    xs = np.array([float(c["bbox"][0]) for c in characters], dtype=np.float32)
    cys = np.array([float(c["centroid"][1]) for c in characters], dtype=np.float32)
    img_w = max(float(image_shape[1]), 1.0)

    if expected_min <= n <= expected_max:
        count_score = 10.0
    else:
        dist = min(abs(n - expected_min), abs(n - expected_max))
        count_score = 10.0 - 2.5 * float(dist)

    median_h = float(np.median(heights))
    h_cv = float(np.std(heights) / max(median_h, 1.0))
    height_score = max(0.0, 1.0 - min(h_cv, 1.5)) * 4.0

    y_spread = float(np.max(cys) - np.min(cys)) / max(median_h, 1.0)
    align_score = max(0.0, 1.0 - min(y_spread, 2.0)) * 3.0

    spacing_score = 0.0
    if n >= 2:
        gaps = np.diff(xs) - widths[:-1]
        median_gap = float(np.median(gaps))
        gap_mad = float(np.median(np.abs(gaps - median_gap)))
        spacing_score = max(0.0, 1.0 - min(gap_mad / max(median_h, 1.0), 2.0)) * 2.0
        overlaps = float(np.sum(gaps < -0.35 * widths[:-1]))
        spacing_score -= overlaps * 1.5

    width_coverage = float((xs.max() + widths[np.argmax(xs)] - xs.min()) / img_w)
    coverage_score = 1.0 if 0.25 <= width_coverage <= 0.98 else -0.5
    total = count_score + height_score + align_score + spacing_score + coverage_score
    return {
        "total": float(total),
        "count": float(count_score),
        "height": float(height_score),
        "align": float(align_score),
        "spacing": float(spacing_score),
        "coverage": float(coverage_score),
    }


def _resolve_border_margin(image_shape: tuple[int, ...], border_margin_ratio: float, min_margin: int = 0) -> int:
    h, w = int(image_shape[0]), int(image_shape[1])
    margin = int(round(min(h, w) * float(border_margin_ratio)))
    if min(h, w) < 40:
        # tiny crops: don't erase edge characters
        return 0
    return max(int(min_margin), margin)


def _resolve_adaptive_block_size(image_shape: tuple[int, ...], ratio: float) -> int:
    h, w = int(image_shape[0]), int(image_shape[1])
    base = int(round(h * float(ratio)))
    block = _odd_int(base, minimum=3)
    max_block = min(h, w)
    if max_block % 2 == 0:
        max_block -= 1
    if max_block >= 3:
        block = min(block, max_block)
    return max(3, block)



def _split_wide_components(
    components: list[dict[str, object]],
    image_shape: tuple[int, ...],
    binary: np.ndarray | None = None,
    *,
    split_width_ratio: float = 1.2,
) -> tuple[list[dict[str, object]], list[dict[str, object]]]:
    """Split merged character blobs using projection valleys when plausible.

    Split only when component looks like >=2 chars merged (wide aspect and width
    near multiple of median width). Valleys must be deep; no split on noise.
    """
    if not components:
        return [], []
    widths = [float(c["bbox"][2]) for c in components]
    heights = [float(c["bbox"][3]) for c in components]
    median_w = float(np.median(np.array(widths, dtype=np.float32)))
    median_h = float(np.median(np.array(heights, dtype=np.float32)))
    if median_h <= 1:
        median_h = float(image_shape[0])
    if median_w <= 1:
        median_w = median_h * 0.6
    out: list[dict[str, object]] = []
    splits: list[dict[str, object]] = []
    for comp in components:
        x, y, w, h = (int(v) for v in comp["bbox"])
        aspect_ratio = float(w) / max(float(h), 1.0)
        rel = float(w) / max(median_w, 1.0)
        n_parts = int(round(rel))
        should_split = aspect_ratio > split_width_ratio and n_parts >= 2 and rel >= 1.6
        if not should_split or binary is None:
            out.append(comp)
            continue
        n_parts = max(2, min(n_parts, 4))
        roi = binary[max(0, y):max(0, y) + h, max(0, x):max(0, x) + w]
        if roi.size == 0 or roi.shape[1] < n_parts * 4:
            out.append(comp)
            continue
        proj = (roi > 0).sum(axis=0).astype(np.float32)
        smooth_k = max(3, int(round(w * 0.06)) | 1)
        kernel = np.ones(smooth_k, dtype=np.float32) / smooth_k
        proj_s = np.convolve(proj, kernel, mode='same')
        cut_xs: list[int] = []
        for k in range(1, n_parts):
            expected = int(round(k * w / n_parts))
            lo = max(1, expected - max(2, int(round(w * 0.20))))
            hi = min(w - 2, expected + max(2, int(round(w * 0.20))))
            if hi <= lo:
                continue
            window = proj_s[lo:hi + 1]
            local = int(lo + int(np.argmin(window)))
            peak = float(np.max(window)) if window.size else 0.0
            val = float(proj_s[local])
            if peak > 0 and val <= peak * 0.65:
                cut_xs.append(local)
        if len(cut_xs) != n_parts - 1:
            out.append(comp)
            continue
        xs = [0] + sorted(set(int(c) for c in cut_xs)) + [w]
        parts = []
        ok = True
        for i in range(len(xs) - 1):
            pw = xs[i + 1] - xs[i]
            if pw < 2 or h < 2:
                ok = False; break
            part = roi[:, xs[i]:xs[i + 1]]
            part_area = float(np.count_nonzero(part))
            part_ar = float(pw) / max(float(h), 1.0)
            if part_ar > 1.3 or part_ar < 0.08:
                ok = False; break
            if part_area < 0.03 * pw * h:
                ok = False; break
            parts.append({
                "bbox": (x + xs[i], y, pw, h),
                "area": part_area,
                "centroid": (x + xs[i] + pw / 2.0, y + h / 2.0),
                "touches_border": bool(comp.get("touches_border", False)),
                "split_from": comp.get("bbox"),
            })
        if ok and len(parts) == n_parts:
            out.extend(parts)
            splits.append({"from": comp.get("bbox"), "to": [p["bbox"] for p in parts], "n": n_parts})
        else:
            out.append(comp)
    out.sort(key=lambda item: (int(item["bbox"][1]), int(item["bbox"][0])))
    return out, splits


def _merge_vertical_fragments(
    components: list[dict[str, object]],
    *,
    x_overlap_ratio: float = 0.55,
    max_vgap_ratio: float = 0.35,
) -> tuple[list[dict[str, object]], list[dict[str, object]]]:
    """Merge vertically stacked fragments (same char broken into top/bottom)."""
    if len(components) < 2:
        return list(components), []
    comps = sorted(components, key=lambda c: (int(c["bbox"][0]), int(c["bbox"][1])))
    used = [False] * len(comps)
    merged: list[dict[str, object]] = []
    merges: list[dict[str, object]] = []
    for i in range(len(comps)):
        if used[i]:
            continue
        x1, y1, w1, h1 = [int(v) for v in comps[i]["bbox"]]
        cur = {"bbox": (x1, y1, w1, h1), "area": float(comps[i].get("area", w1*h1)), "centroid": comps[i].get("centroid", (x1+w1/2,y1+h1/2)), "touches_border": bool(comps[i].get("touches_border", False))}
        merged_any = False
        for j in range(i+1, len(comps)):
            if used[j]:
                continue
            x2,y2,w2,h2 = [int(v) for v in comps[j]["bbox"]]
            # horizontal overlap
            ox1 = max(x1, x2); ox2 = min(x1+w1, x2+w2)
            overlap = max(0, ox2-ox1)
            minw = max(1, min(w1,w2))
            # vertical proximity
            vgap = min(abs((y1+h1)-y2), abs((y2+h2)-y1))
            maxh = max(h1,h2)
            if overlap / minw >= x_overlap_ratio and vgap <= max_vgap_ratio * maxh:
                nx1 = min(x1,x2); ny1=min(y1,y2)
                nx2 = max(x1+w1,x2+w2); ny2=max(y1+h1,y2+h2)
                cur = {"bbox":(nx1,ny1,nx2-nx1,ny2-ny1), "area": float(cur.get("area",0)+comps[j].get("area",w2*h2)), "centroid": ((nx1+nx2)/2,(ny1+ny2)/2), "touches_border": bool(cur.get("touches_border")) or bool(comps[j].get("touches_border"))}
                x1,y1,w1,h1 = cur["bbox"]
                used[j]=True
                merged_any=True
                merges.append({"a": comps[i].get("bbox"), "b": comps[j].get("bbox"), "into": cur["bbox"]})
        used[i]=True
        merged.append(cur)
    merged.sort(key=lambda item: (int(item["bbox"][1]), int(item["bbox"][0])))
    return merged, merges


def _try_recover_missing_chars(
    gray: np.ndarray,
    binary: np.ndarray,
    characters: list[dict[str, object]],
    image_shape: tuple[int, ...],
    *,
    max_insert: int = 2,
    expected_min: int = 6,
) -> tuple[list[dict[str, object]], list[dict[str, object]]]:
    """Recover missing chars by re-binarizing large gaps (evidence of pixels only).

    Runs when there are >=2 anchor chars and the sequence is shorter than a full
    plate or shows a large spacing gap. A gap is considered when it is
    meaningfully larger than the typical inter-char gap (or ~0.85*pitch).
    """
    if len(characters) < 2 or len(characters) >= 8:
        return list(characters), []
    chars = sorted(characters, key=lambda c: (int(c["bbox"][1]), int(c["bbox"][0])))
    xs = [int(c["bbox"][0]) for c in chars]
    ws = [int(c["bbox"][2]) for c in chars]
    hs = [int(c["bbox"][3]) for c in chars]
    ys = [int(c["bbox"][1]) for c in chars]
    median_w = float(np.median(ws))
    median_h = float(np.median(hs))
    gaps = [xs[i + 1] - (xs[i] + ws[i]) for i in range(len(chars) - 1)]
    median_gap = float(np.median(gaps)) if gaps else median_w * 0.2
    pitch = median_w + max(0.0, median_gap)
    if pitch <= 1:
        return list(chars), []
    img_h, img_w = image_shape[:2]
    insertions: list[dict[str, object]] = []
    added: list[dict[str, object]] = []
    need_more = len(chars) < int(expected_min)
    for i in range(len(chars) - 1):
        x0 = xs[i] + ws[i]
        x1 = xs[i + 1]
        gap = x1 - x0
        # Trigger on a clear missing-char gap (typical 1-char hole) or when short.
        gap_threshold = max(0.85 * pitch, median_gap + 0.55 * median_w, 0.75 * median_w)
        if gap < gap_threshold and not (need_more and gap > 0.65 * pitch):
            continue
        slots = int(round(gap / max(pitch, 1.0)))
        if slots < 1:
            slots = 1
        slots = max(1, min(slots, max_insert, 8 - len(chars) - len(added)))
        for s in range(slots):
            sx0 = int(round(x0 + s * gap / max(slots, 1) + gap * 0.08))
            sx1 = int(round(x0 + (s + 1) * gap / max(slots, 1) - gap * 0.08))
            sx0 = max(0, min(img_w - 2, sx0))
            sx1 = max(sx0 + 2, min(img_w, sx1))
            sy0 = max(0, int(round(min(ys[i], ys[i + 1]) - 0.20 * median_h)))
            sy1 = min(img_h, int(round(max(ys[i] + hs[i], ys[i + 1] + hs[i + 1]) + 0.20 * median_h)))
            roi = gray[sy0:sy1, sx0:sx1]
            if roi.size == 0 or roi.shape[0] < 5 or roi.shape[1] < 3:
                continue
            roi_enh = cv2.GaussianBlur(roi, (3, 3), 0)
            _thr, local = cv2.threshold(roi_enh, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
            fg = (local > 0).astype(np.uint8)
            if fg.mean() > 0.70:
                local = cv2.bitwise_not(local)
                fg = (local > 0).astype(np.uint8)
            if fg.mean() < 0.01 or fg.mean() > 0.85:
                continue
            num, _labels, stats, centroids = cv2.connectedComponentsWithStats(local, connectivity=8)
            for lbl in range(1, num):
                bx, by, bw, bh, area = [int(v) for v in stats[lbl]]
                if bh < 0.30 * median_h or bh > 1.5 * median_h:
                    continue
                if bw < 0.06 * median_w or bw > 1.8 * median_w:
                    continue
                if area < 0.04 * bw * bh:
                    continue
                ar = bw / max(float(bh), 1.0)
                if ar < 0.06 or ar > 1.4:
                    continue
                cand = {
                    "bbox": (sx0 + bx, sy0 + by, bw, bh),
                    "area": float(area),
                    "centroid": (sx0 + float(centroids[lbl][0]), sy0 + float(centroids[lbl][1])),
                    "recovered_from_gap": True,
                }
                if any(abs(cand['bbox'][0] - c['bbox'][0]) < 0.35 * median_w and abs(cand['bbox'][1] - c['bbox'][1]) < 0.35 * median_h for c in chars + added):
                    continue
                added.append(cand)
                insertions.append({"gap_index": i, "bbox": cand["bbox"], "gap": float(gap), "pitch": float(pitch)})
                break
        if len(added) >= max_insert:
            break
    if not added:
        return list(chars), []
    merged = list(chars) + added
    merged.sort(key=lambda c: (int(c["bbox"][1]), int(c["bbox"][0])))
    return merged, insertions

def _run_segmentation_attempt(
    plate_image: np.ndarray,
    gray: np.ndarray,
    *,
    enhance_method: str,
    clip_limit: float,
    tile_grid_size: tuple[int, int],
    binarize_method: str,
    invert: bool | str,
    block_size: int,
    c: float,
    min_area: int,
    max_area_ratio: float,
    min_aspect_ratio: float,
    max_aspect_ratio: float,
    min_height_ratio: float,
    max_height_ratio: float,
    min_area_ratio: float,
    border_margin: int,
    padding: int,
    connectivity: int,
    expected_min: int,
    expected_max: int,
) -> dict[str, object]:
    """Run one full segmentation attempt and return result + diagnostics."""
    enhanced = enhance_contrast_for_segmentation(
        gray,
        method=enhance_method,
        clip_limit=clip_limit,
        tile_grid_size=tile_grid_size,
    )
    raw_binary = binarize_characters(
        enhanced,
        method=binarize_method,
        invert=False,
        block_size=block_size,
        c=c,
    )

    if isinstance(invert, str):
        inv_norm = invert.strip().lower()
        if inv_norm == "auto":
            binary, polarity, polarity_info = _select_binary_polarity(
                raw_binary,
                border_margin=border_margin,
                min_height_ratio=min_height_ratio,
                max_height_ratio=max_height_ratio,
                min_aspect_ratio=min_aspect_ratio,
                max_aspect_ratio=max_aspect_ratio,
                min_area_ratio=min_area_ratio,
                max_area_ratio=max_area_ratio,
            )
        elif inv_norm in {"normal", "false", "0"}:
            binary, polarity, polarity_info = raw_binary, "normal", {"selected": "normal", "forced": True}
        elif inv_norm in {"inverted", "invert", "true", "1"}:
            binary, polarity, polarity_info = cv2.bitwise_not(raw_binary), "inverted", {"selected": "inverted", "forced": True}
        else:
            raise ValueError("invert string must be 'auto', 'normal' or 'inverted'.")
    else:
        if bool(invert):
            binary, polarity, polarity_info = cv2.bitwise_not(raw_binary), "inverted", {"selected": "inverted", "forced": True}
        else:
            binary, polarity, polarity_info = raw_binary, "normal", {"selected": "normal", "forced": True}

    cleaned_binary = _clear_border_margin(binary, border_margin)
    components, labels, _stats, num_labels = _components_from_binary(
        cleaned_binary, connectivity=connectivity, border_margin=border_margin
    )

    kept_components, rejected_components = filter_character_components(
        components,
        image_shape=cleaned_binary.shape,
        min_area=min_area,
        max_area_ratio=max_area_ratio,
        min_aspect_ratio=min_aspect_ratio,
        max_aspect_ratio=max_aspect_ratio,
        min_height_ratio=min_height_ratio,
        max_height_ratio=max_height_ratio,
        min_area_ratio=min_area_ratio,
        reject_border_touching=True,
        border_margin=border_margin,
        return_rejected=True,
    )

    # Convert kept list (original dict components) to dicts for clustering.
    kept_dicts: list[dict[str, object]] = []
    for comp in kept_components:
        if isinstance(comp, dict):
            kept_dicts.append(comp)
        else:
            (x, y, w, h), area = _extract_component_bbox_and_area(comp)
            kept_dicts.append({"bbox": (x, y, w, h), "area": float(area), "centroid": (x + w / 2.0, y + h / 2.0), "label_id": None})

    line_kept, line_rejected, line_info = _cluster_components_by_text_line(
        kept_dicts, cleaned_binary.shape
    )

    # Merge vertically stacked fragments (broken strokes) before split.
    merged_kept, merges = _merge_vertical_fragments(line_kept)

    # Split wide merged components (e.g. two chars touching).
    split_kept, splits = _split_wide_components(merged_kept, cleaned_binary.shape, cleaned_binary, split_width_ratio=1.2)

    ordered_components = sort_components_left_to_right(split_kept)
    characters = extract_character_crops(plate_image, ordered_components, padding=padding)
    characters.sort(key=lambda item: (int(item["bbox"][1]), int(item["bbox"][0])))

    # Guard against duplicate/overlapping boxes from fragmented strokes.
    deduped: list[dict[str, object]] = []
    for ch in characters:
        x, y, w, h = ch["bbox"]
        keep = True
        for i, prev in enumerate(deduped):
            px, py, pw, ph = prev["bbox"]
            inter_x1 = max(x, px)
            inter_y1 = max(y, py)
            inter_x2 = min(x + w, px + pw)
            inter_y2 = min(y + h, py + ph)
            inter = max(0, inter_x2 - inter_x1) * max(0, inter_y2 - inter_y1)
            min_area_box = float(min(w * h, pw * ph))
            if min_area_box > 0 and inter / min_area_box > 0.6:
                # keep the taller / larger one
                if (h * w) > (ph * pw):
                    deduped[i] = ch
                keep = False
                break
        if keep:
            deduped.append(ch)
    characters = deduped

    # Gap recovery: re-binarize large gaps locally and insert only real components.
    recovered = []
    gap_debug = {"attempted": False, "reason": "not_needed", "n_before": len(characters)}
    if 2 <= len(characters) < max(8, expected_min + 1):
        gap_debug["attempted"] = True
        gap_debug["reason"] = "running"
        chars_plus, recovered = _try_recover_missing_chars(
            gray,
            cleaned_binary,
            characters,
            cleaned_binary.shape,
            max_insert=min(3, max(0, expected_max - len(characters))),
            expected_min=expected_min,
        )
        gap_debug["n_added"] = len(recovered)
        if recovered:
            characters = extract_character_crops(plate_image, chars_plus, padding=padding)
            characters.sort(key=lambda item: (int(item["bbox"][1]), int(item["bbox"][0])))
            gap_debug["reason"] = "recovered"
        else:
            gap_debug["reason"] = "no_evidence"
    else:
        gap_debug["reason"] = f"gate_n={len(characters)}"

    score = _score_segmentation_attempt(characters, cleaned_binary.shape, expected_min=expected_min, expected_max=expected_max)
    return {
        "characters": characters,
        "score": score,
        "enhanced": enhanced,
        "binary": cleaned_binary,
        "raw_binary": raw_binary,
        "labels": labels,
        "labels_vis": _build_labels_visualization(labels),
        "num_labels": int(num_labels),
        "components_total": len(components),
        "components_kept": len(split_kept),
        "components_rejected": len(rejected_components) + len(line_rejected),
        "rejected": list(rejected_components) + list(line_rejected),
        "polarity": polarity,
        "polarity_info": polarity_info,
        "line_info": line_info,
        "merges": merges,
        "splits": splits,
        "recovered_gaps": recovered,
        "gap_debug": gap_debug,
        "params": {
            "enhance_method": enhance_method,
            "clip_limit": clip_limit,
            "tile_grid_size": tile_grid_size,
            "binarize_method": binarize_method,
            "invert": invert,
            "block_size": block_size,
            "c": c,
            "min_area": min_area,
            "max_area_ratio": max_area_ratio,
            "min_aspect_ratio": min_aspect_ratio,
            "max_aspect_ratio": max_aspect_ratio,
            "min_height_ratio": min_height_ratio,
            "max_height_ratio": max_height_ratio,
            "min_area_ratio": min_area_ratio,
            "border_margin": border_margin,
            "padding": padding,
            "connectivity": connectivity,
        },
    }


def segment_characters(
    plate_image: np.ndarray,
    return_debug: bool = False,
    **kwargs,
) -> list[dict[str, object]] | tuple[list[dict[str, object]], dict[str, object]]:
    """Segment character candidates from a license-plate crop.

    Pipeline:
    1. Contrast enhancement.
    2. Binarization.
    3. Automatic polarity selection (normal/inverted) unless forced.
    4. Connected-components extraction.
    5. Geometric filtering (relative thresholds) + border cleanup.
    6. Dominant text-line clustering.
    7. Left-to-right ordering and crop extraction.
    8. Retry ladder with scoring when result is weak.

    The count prior only ranks attempts (never creates synthetic crops).
    """
    if not isinstance(return_debug, bool):
        raise ValueError(f"return_debug must be a boolean, got {type(return_debug).__name__}.")

    validate_image(plate_image, name="plate_image")
    gray = to_grayscale(plate_image)
    h, w = gray.shape[:2]

    enhance_method = kwargs.pop("enhance_method", "auto")
    clip_limit = kwargs.pop("clip_limit", 2.0)
    tile_grid_size = kwargs.pop("tile_grid_size", None)

    binarize_method = kwargs.pop("binarize_method", "auto")
    invert = kwargs.pop("invert", "auto")
    block_size = kwargs.pop("block_size", None)
    c = kwargs.pop("c", 5.0)

    min_area = kwargs.pop("min_area", 0)
    max_area_ratio = kwargs.pop("max_area_ratio", 0.35)
    min_aspect_ratio = kwargs.pop("min_aspect_ratio", 0.08)
    max_aspect_ratio = kwargs.pop("max_aspect_ratio", 1.1)
    min_height_ratio = kwargs.pop("min_height_ratio", 0.30)
    max_height_ratio = kwargs.pop("max_height_ratio", 0.96)
    min_area_ratio = kwargs.pop("min_area_ratio", 0.0015)

    padding = kwargs.pop("padding", 2)
    connectivity = kwargs.pop("connectivity", 8)
    border_margin = kwargs.pop("border_margin", None)
    border_margin_ratio = kwargs.pop("border_margin_ratio", 0.03)
    expected_min_chars = kwargs.pop("expected_min_chars", 5)
    expected_max_chars = kwargs.pop("expected_max_chars", 8)
    max_attempts = kwargs.pop("max_attempts", 18)

    if kwargs:
        unknown = ", ".join(sorted(kwargs.keys()))
        raise ValueError(f"Unknown segment_characters argument(s): {unknown}")

    if not isinstance(connectivity, int) or connectivity not in (4, 8):
        raise ValueError(f"connectivity must be 4 or 8, got {connectivity!r}.")
    if not isinstance(padding, int) or isinstance(padding, bool) or padding < 0:
        raise ValueError(f"padding must be an integer >= 0, got {padding!r}.")
    if not isinstance(expected_min_chars, int) or not isinstance(expected_max_chars, int):
        raise ValueError("expected_min_chars/expected_max_chars must be integers.")
    if expected_min_chars < 1 or expected_max_chars < expected_min_chars:
        raise ValueError("Expected char range must satisfy 1 <= min <= max.")
    if not isinstance(max_attempts, int) or max_attempts < 1:
        raise ValueError("max_attempts must be an integer >= 1.")

    # Accept float border_margin as ratio for backward/robustness (main passes ratio via border_margin_ratio).
    if isinstance(border_margin, float) and not isinstance(border_margin, bool):
        border_margin_ratio = border_margin
        border_margin = None
    if border_margin is None:
        border_margin = _resolve_border_margin((h, w), border_margin_ratio, min_margin=1)
    if not isinstance(border_margin, int) or isinstance(border_margin, bool) or border_margin < 0:
        raise ValueError(f"border_margin must be an integer >= 0, got {border_margin!r}.")

    if tile_grid_size is None:
        # Small crops need smaller tiles; large crops can use default 8x8.
        tile = 4 if min(h, w) < 80 else 8
        tile_grid_size = (tile, tile)

    if block_size is None:
        block_size = _resolve_adaptive_block_size((h, w), ratio=0.45)

    # Build attempt ladder. We always try at least one attempt; if the result is
    # weak (< expected_min) we keep trying alternatives and keep the best score.
    enhance_methods = [enhance_method] if enhance_method != "auto" else (["normalize", "clahe"] if min(h, w) < 60 else ["clahe", "normalize"])
    bin_methods = [binarize_method] if binarize_method != "auto" else ["otsu", "adaptive_gaussian", "adaptive_mean"]
    c_values = [float(c)]
    for delta in (-2.0, 2.0, -4.0, 4.0):
        cand = float(c) + delta
        if cand not in c_values:
            c_values.append(cand)

    block_candidates = [int(block_size)]
    for factor in (0.35, 0.55, 0.75):
        blk = _resolve_adaptive_block_size((h, w), ratio=factor)
        if blk not in block_candidates:
            block_candidates.append(blk)

    relax_levels = [
        (min_height_ratio, max_height_ratio, min_aspect_ratio, max_aspect_ratio, min_area_ratio, max_area_ratio, border_margin),
        (max(0.20, min_height_ratio - 0.08), min(0.99, max_height_ratio + 0.02), max(0.05, min_aspect_ratio - 0.03), min(1.2, max_aspect_ratio + 0.1), max(0.001, min_area_ratio * 0.7), min(0.45, max_area_ratio + 0.05), max(0, border_margin - 1)),
        (max(0.18, min_height_ratio - 0.12), 0.99, 0.05, 1.2, max(0.0008, min_area_ratio * 0.5), min(0.5, max_area_ratio + 0.1), max(0, border_margin - 2)),
    ]

    attempts: list[dict[str, object]] = []
    best: dict[str, object] | None = None
    # Deterministic ordered ladder.
    stop = False
    for relax_i, (r_min_h, r_max_h, r_min_ar, r_max_ar, r_min_area_ratio, r_max_area_ratio, r_margin) in enumerate(relax_levels):
        for em in enhance_methods:
            for bm in bin_methods:
                local_block_candidates = block_candidates if bm != "otsu" else [block_candidates[0]]
                local_c_values = c_values if bm != "otsu" else [float(c)]
                for bs in local_block_candidates:
                    for cc in local_c_values:
                        if len(attempts) >= max_attempts and best is not None:
                            stop = True
                            break
                        try:
                            result = _run_segmentation_attempt(
                                plate_image,
                                gray,
                                enhance_method=em,
                                clip_limit=clip_limit,
                                tile_grid_size=tile_grid_size,
                                binarize_method=bm,
                                invert=invert,
                                block_size=bs,
                                c=cc,
                                min_area=min_area,
                                max_area_ratio=r_max_area_ratio,
                                min_aspect_ratio=r_min_ar,
                                max_aspect_ratio=r_max_ar,
                                min_height_ratio=r_min_h,
                                max_height_ratio=r_max_h,
                                min_area_ratio=r_min_area_ratio,
                                border_margin=r_margin,
                                padding=padding,
                                connectivity=connectivity,
                                expected_min=expected_min_chars,
                                expected_max=expected_max_chars,
                            )
                        except ValueError:
                            continue
                        attempt_summary = {
                            "index": len(attempts),
                            "enhance_method": em,
                            "binarize_method": bm,
                            "block_size": bs,
                            "c": cc,
                            "relax_level": relax_i,
                            "polarity": result["polarity"],
                            "n_chars": len(result["characters"]),
                            "score": result["score"]["total"],
                        }
                        result["attempt_summary"] = attempt_summary
                        attempts.append(attempt_summary)
                        if best is None or float(result["score"]["total"]) > float(best["score"]["total"]):
                            best = result
                        # Early exit when good enough.
                        nres = len(result["characters"])
                        spacing_irregular = False
                        if nres >= 2:
                            xs=[int(c['bbox'][0]) for c in result['characters']]
                            ws=[int(c['bbox'][2]) for c in result['characters']]
                            hs=[int(c['bbox'][3]) for c in result['characters']]
                            gaps=[(xs[i+1]-(xs[i]+ws[i])) for i in range(len(result['characters'])-1)]
                            if gaps:
                                med=float(np.median(gaps)); mad=float(np.median(np.abs(np.array(gaps)-med)))
                                spacing_irregular = mad > max(2.0, 0.35*max(1.0,float(np.median(hs))))
                        # Retry when count < 6 or spacing irregular.
                        if 6 <= nres <= 8 and not spacing_irregular and float(result["score"]["total"]) >= 12.0:
                            stop = True
                            break
                        if (5 <= nres <= 8) and not spacing_irregular and len(attempts) >= 6:
                            # acceptable but don't over-search
                            pass
                    if stop:
                        break
                if stop:
                    break
            if stop:
                break
        if stop:
            break
        # if no decent result yet, continue relaxing.

    if best is None:
        # Should not happen, but keep contract safe.
        empty_debug = {
            "enhanced": gray,
            "binary": np.zeros_like(gray),
            "labels": np.zeros_like(gray, dtype=np.int32),
            "labels_vis": np.zeros((h, w, 3), dtype=np.uint8),
            "num_labels": 0,
            "components_total": 0,
            "components_kept": 0,
            "components_rejected": 0,
            "rejected": [],
            "attempts": attempts,
            "selected_attempt": None,
            "error": "no_attempt_succeeded",
        }
        if return_debug:
            return [], empty_debug
        return []

    characters = list(best["characters"])
    if return_debug:
        debug = {
            "enhanced": best["enhanced"],
            "binary": best["binary"],
            "raw_binary": best["raw_binary"],
            "labels": best["labels"],
            "labels_vis": best["labels_vis"],
            "num_labels": best["num_labels"],
            "components_total": best["components_total"],
            "components_kept": best["components_kept"],
            "components_rejected": best["components_rejected"],
            "rejected": best["rejected"],
            "polarity": best["polarity"],
            "polarity_info": best["polarity_info"],
            "line_info": best["line_info"],
            "params": best["params"],
            "attempts": attempts,
            "selected_attempt": best.get("attempt_summary"),
            "score": best.get("score"),
        }
        return characters, debug
    return characters
