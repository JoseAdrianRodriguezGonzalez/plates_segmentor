"""Character segmentation utilities for license plate crops.

This module contains preprocessing helpers used before/for character
segmentation on cropped license plate images.
"""

from __future__ import annotations

import cv2
import numpy as np

from .preprocessing import apply_clahe, to_grayscale, validate_image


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

    Args:
        image (np.ndarray): Input plate crop (grayscale or BGR/BGRA).
        method (str): Contrast enhancement method. Supported values:
            ``"clahe"`` (adaptive histogram equalization) and ``"normalize"``
            (global min-max contrast stretching via ``cv2.normalize``).
        clip_limit (float): CLAHE clip limit. Used only when ``method`` is
            ``"clahe"``.
        tile_grid_size (tuple[int, int]): CLAHE tile grid size ``(cols, rows)``.
            Used only when ``method`` is ``"clahe"``.

    Returns:
        np.ndarray: Contrast-enhanced grayscale image with dtype ``uint8``.

    Raises:
        ValueError: If the image is invalid or ``method`` is unsupported.
    """
    gray = to_grayscale(image)

    if not isinstance(method, str):
        raise ValueError(
            f"method must be a string, got {type(method).__name__}."
        )

    method_norm = method.strip().lower()

    if method_norm == "clahe":
        # For very small plate crops, keep CLAHE tiles <= image size.
        h, w = gray.shape[:2]
        grid_x = min(int(tile_grid_size[0]), max(w, 1))
        grid_y = min(int(tile_grid_size[1]), max(h, 1))
        enhanced = apply_clahe(
            gray,
            clip_limit=clip_limit,
            tile_grid_size=(max(grid_x, 1), max(grid_y, 1)),
        )
    elif method_norm == "normalize":
        # Global contrast stretching. Works well as a simple fallback and is
        # safe for very small crops.
        if gray.size == 0:
            # Defensive: to_grayscale already rejects empty inputs.
            raise ValueError("Input image is empty.")

        min_val = int(gray.min())
        max_val = int(gray.max())
        if min_val == max_val:
            # Avoid a no-op normalize on constant images; return a valid uint8 copy.
            enhanced = gray.copy()
        else:
            enhanced = cv2.normalize(
                gray,
                None,
                alpha=0,
                beta=255,
                norm_type=cv2.NORM_MINMAX,
            )
    else:
        raise ValueError(
            "Unsupported method "
            f"{method!r}. Supported methods: 'clahe', 'normalize'."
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

    The input is converted to grayscale when needed, then thresholded to produce
    a binary mask (0/255) suitable for contour/connected-component extraction.

    Method selection criteria:
    - ``"otsu"``: preferred when illumination is fairly uniform and the
      grayscale histogram is approximately bimodal (dark characters on a light
      background, or vice versa). It computes one global threshold automatically.
    - ``"adaptive_gaussian"`` / ``"adaptive_mean"``: preferred for crops with
      irregular illumination, shadows, glare, or local contrast changes. They
      compute local thresholds per neighborhood, which is more robust when a
      single global threshold would erase characters in darker/brighter areas.
      ``adaptive_gaussian`` usually gives smoother results on noisy crops.

    Args:
        image (np.ndarray): Input plate crop (grayscale or color).
        method (str): Binarization method. Supported: ``"otsu"``,
            ``"adaptive_gaussian"``, ``"adaptive_mean"``.
        invert (bool): If ``True``, use inverted thresholding
            (``cv2.THRESH_BINARY_INV``) so characters become white (255) on a
            black background (0) when the original characters are darker.
        block_size (int): Odd neighborhood size (>= 3) for adaptive methods.
            Ignored by ``"otsu"``. For very small crops, it is clamped to the
            largest valid odd size that fits the image.
        c (float): Constant subtracted from the adaptive local threshold.
            Higher values make the result darker (fewer white pixels). Ignored
            by ``"otsu"``.

    Returns:
        np.ndarray: Binary image with dtype ``uint8`` and values in {0, 255}.

    Raises:
        ValueError: If inputs/parameters are invalid.
    """
    gray = to_grayscale(image)

    if not isinstance(method, str):
        raise ValueError(
            f"method must be a string, got {type(method).__name__}."
        )
    if not isinstance(invert, bool):
        raise ValueError(
            f"invert must be a boolean, got {type(invert).__name__}."
        )
    if not isinstance(block_size, int) or isinstance(block_size, bool):
        raise ValueError(
            f"block_size must be an integer >= 3, got {block_size!r}."
        )
    if block_size < 3 or block_size % 2 != 1:
        raise ValueError(
            "block_size must be an odd integer >= 3, "
            f"got {block_size!r}."
        )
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
            # Tiny crops cannot support a local adaptive window; fall back to
            # Otsu while still returning a valid binary mask.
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
            f"{method!r}. Supported methods: 'otsu', 'adaptive_gaussian', "
            "'adaptive_mean'."
        )

    if binary.dtype != np.uint8:
        binary = np.clip(binary, 0, 255).astype(np.uint8)

    # Ensure strict binary output (0/255) even if an OpenCV backend behaves oddly.
    binary = np.where(binary > 0, 255, 0).astype(np.uint8)
    return binary


def _extract_component_bbox_and_area(
    component: object,
) -> tuple[tuple[int, int, int, int], float]:
    """Extract ``(x, y, w, h)`` and area from a component representation.

    Supported formats:
    - dict with ``bbox``/``rect``/(``x``,``y``,``w``,``h``) and optional ``area``
    - dict with ``contour``
    - 4-value bbox sequence ``(x, y, w, h)``
    - 5-value connected-component stat row ``(x, y, w, h, area)``
    - contour-like ndarray/list compatible with ``cv2.boundingRect``
    """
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
        # Contour-like input.
        x, y, w, h = cv2.boundingRect(arr)
        return (int(x), int(y), int(w), int(h)), float(int(w) * int(h))

    flat = arr.reshape(-1)
    if flat.size == 4:
        x, y, w, h = (int(v) for v in flat.tolist())
        return (x, y, w, h), float(w * h)
    if flat.size >= 5:
        x, y, w, h, area = (float(v) for v in flat.tolist()[:5])
        return (int(x), int(y), int(w), int(h)), float(area)

    raise ValueError(
        "Unsupported component format. Expected a bbox/contour/stats structure."
    )


def filter_character_components(
    components: list[object] | tuple[object, ...],
    image_shape: tuple[int, ...],
    min_area: int = 80,
    max_area_ratio: float = 0.3,
    min_aspect_ratio: float = 0.1,
    max_aspect_ratio: float = 1.2,
    min_height_ratio: float = 0.25,
    max_height_ratio: float = 0.98,
    return_rejected: bool = False,
) -> list[object] | tuple[list[object], list[dict[str, object]]]:
    """Filter connected components/geometric candidates likely to be characters.

    The filter uses only geometry (no external data or file-path heuristics):
    absolute area, area relative to the crop, aspect ratio, relative height,
    and basic bounds checks to reject absurd positions/sizes.

    Args:
        components (list[object] | tuple[object, ...]): Candidate components.
            Each item may be a contour, a ``(x, y, w, h)`` bbox, a
            ``(x, y, w, h, area)`` stat row, or a dict containing bbox/contour.
        image_shape (tuple[int, ...]): Plate crop shape ``(H, W)`` or
            ``(H, W, C)``.
        min_area (int): Minimum component area in pixels.
        max_area_ratio (float): Maximum allowed component area as a fraction of
            the crop area.
        min_aspect_ratio (float): Minimum ``width / height``.
        max_aspect_ratio (float): Maximum ``width / height``.
        min_height_ratio (float): Minimum component height relative to crop
            height.
        max_height_ratio (float): Maximum component height relative to crop
            height.
        return_rejected (bool): When ``True``, also return rejected components
            with reasons for debugging.

    Returns:
        list[object] | tuple[list[object], list[dict[str, object]]]:
        Filtered components preserving original objects. If
        ``return_rejected`` is ``True``, returns ``(kept, rejected)`` where each
        rejected item includes ``component``, ``bbox``, and ``reason``.
    """
    if not isinstance(components, (list, tuple)):
        raise ValueError(
            "components must be a list or tuple, "
            f"got {type(components).__name__}."
        )

    if not isinstance(image_shape, (tuple, list)) or len(image_shape) < 2:
        raise ValueError(
            "image_shape must be a tuple/list with at least (H, W), "
            f"got {image_shape!r}."
        )

    try:
        img_h = int(image_shape[0])
        img_w = int(image_shape[1])
    except (TypeError, ValueError) as exc:
        raise ValueError(
            f"image_shape values must be integers, got {image_shape!r}."
        ) from exc

    if img_h <= 0 or img_w <= 0:
        raise ValueError(
            f"image_shape height/width must be > 0, got {image_shape!r}."
        )

    if not isinstance(min_area, int) or isinstance(min_area, bool) or min_area < 0:
        raise ValueError(f"min_area must be an integer >= 0, got {min_area!r}.")
    if not isinstance(max_area_ratio, (int, float)) or isinstance(max_area_ratio, bool):
        raise ValueError(
            f"max_area_ratio must be a number in (0, 1], got {max_area_ratio!r}."
        )
    if not (0 < float(max_area_ratio) <= 1.0):
        raise ValueError(
            f"max_area_ratio must be a number in (0, 1], got {max_area_ratio!r}."
        )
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
        raise ValueError(
            f"return_rejected must be a boolean, got {type(return_rejected).__name__}."
        )

    image_area = float(img_h * img_w)
    max_area = float(max_area_ratio) * image_area

    kept: list[object] = []
    rejected: list[dict[str, object]] = []

    for index, component in enumerate(components):
        try:
            (x, y, w, h), area = _extract_component_bbox_and_area(component)
        except (ValueError, TypeError) as exc:
            rejected.append(
                {
                    "component": component,
                    "bbox": None,
                    "reason": f"invalid_component:{exc}",
                    "index": index,
                }
            )
            continue

        reasons: list[str] = []
        if w <= 0 or h <= 0:
            reasons.append("non_positive_size")
        if x < 0 or y < 0 or x + w > img_w or y + h > img_h:
            reasons.append("out_of_bounds")
        if area < float(min_area):
            reasons.append("area_too_small")
        if area > max_area:
            reasons.append("area_too_large")
        if w > img_w or h > img_h:
            reasons.append("size_exceeds_image")

        aspect_ratio = (float(w) / float(h)) if h > 0 else 0.0
        if h > 0 and (
            aspect_ratio < float(min_aspect_ratio)
            or aspect_ratio > float(max_aspect_ratio)
        ):
            reasons.append("aspect_ratio_out_of_range")

        height_ratio = (float(h) / float(img_h)) if img_h > 0 else 0.0
        if h > 0 and (
            height_ratio < float(min_height_ratio)
            or height_ratio > float(max_height_ratio)
        ):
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


def sort_components_left_to_right(
    components: list[object] | tuple[object, ...],
) -> list[object]:
    """Sort character-like components from left to right.

    Components are ordered primarily by bbox ``x`` coordinate and secondarily by
    ``y`` to produce a deterministic horizontal sequence.

    Args:
        components (list[object] | tuple[object, ...]): Components in any format
            supported by ``_extract_component_bbox_and_area`` (contours, bbox
            tuples/lists, connected-component stat rows, or dicts).

    Returns:
        list[object]: New list with the same component objects sorted
        left-to-right.

    Raises:
        ValueError: If ``components`` is not a list/tuple or a component cannot
            be interpreted as a geometric component.
    """
    if not isinstance(components, (list, tuple)):
        raise ValueError(
            "components must be a list or tuple, "
            f"got {type(components).__name__}."
        )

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
    """Extract ordered character crops from a plate image.

    Components are sorted left-to-right before extraction so the returned
    sequence matches reading order for a single-row plate crop.

    Args:
        image (np.ndarray): Plate image/crop (grayscale or color).
        components (list[object] | tuple[object, ...]): Character component
            candidates.
        padding (int): Pixels of padding added around each bbox before cropping.
            The padded box is clamped to image boundaries.

    Returns:
        list[dict[str, object]]: Ordered crops. Each item contains:
            - ``bbox``: original component bbox ``(x, y, w, h)``.
            - ``crop``: cropped image patch as ``np.ndarray``.
            - ``centroid``: bbox centroid ``(cx, cy)`` as floats.
            - ``area``: component area as float.
            - ``label_id``: component label/id when available, else ``None``.

    Raises:
        ValueError: If inputs are invalid.
    """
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
            # Skip degenerate/empty crop after clamping.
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

    # Deterministic pseudo-colors per label (background stays black).
    labels_u8 = ((labels_arr.astype(np.int32) * 37) % 256).astype(np.uint8)
    vis = cv2.applyColorMap(labels_u8, cv2.COLORMAP_TURBO)
    vis[labels_arr == 0] = (0, 0, 0)
    return vis


def segment_characters(
    plate_image: np.ndarray,
    return_debug: bool = False,
    **kwargs,
) -> list[dict[str, object]] | tuple[list[dict[str, object]], dict[str, object]]:
    """Segment character candidates from a license-plate crop.

    Pipeline:
    1. Contrast enhancement.
    2. Binarization.
    3. Connected-components extraction.
    4. Geometric filtering.
    5. Left-to-right ordering.
    6. Character crop extraction.

    Args:
        plate_image (np.ndarray): Cropped plate image (BGR or grayscale).
        return_debug (bool): If ``True``, return ``(characters, debug)`` where
            ``debug`` contains intermediate images and filtering details.
        **kwargs: Optional pipeline parameters.
            Enhancement: ``enhance_method`` ("clahe"/"normalize"),
            ``clip_limit``, ``tile_grid_size``.
            Binarization: ``binarize_method`` ("otsu"/"adaptive_gaussian"/
            "adaptive_mean"), ``invert``, ``block_size``, ``c``.
            Filtering: ``min_area``, ``max_area_ratio``, ``min_aspect_ratio``,
            ``max_aspect_ratio``, ``min_height_ratio``, ``max_height_ratio``.
            Extraction: ``padding``.
            Components: ``connectivity`` (4 or 8).

    Returns:
        list[dict[str, object]] | tuple[list[dict[str, object]], dict[str, object]]:
        Ordered list of segmented character dicts with keys ``bbox``, ``crop``,
        ``centroid``, ``area``, and ``label_id``. Returns an empty list when no
        characters are found. If ``return_debug`` is ``True``, also returns a
        debug dictionary with intermediate images and diagnostics.
    """
    if not isinstance(return_debug, bool):
        raise ValueError(
            f"return_debug must be a boolean, got {type(return_debug).__name__}."
        )

    validate_image(plate_image, name="plate_image")
    gray = to_grayscale(plate_image)

    enhance_method = kwargs.pop("enhance_method", "clahe")
    clip_limit = kwargs.pop("clip_limit", 2.0)
    tile_grid_size = kwargs.pop("tile_grid_size", (8, 8))

    binarize_method = kwargs.pop("binarize_method", "otsu")
    invert = kwargs.pop("invert", False)
    block_size = kwargs.pop("block_size", 15)
    c = kwargs.pop("c", 5)

    min_area = kwargs.pop("min_area", 80)
    max_area_ratio = kwargs.pop("max_area_ratio", 0.3)
    min_aspect_ratio = kwargs.pop("min_aspect_ratio", 0.1)
    max_aspect_ratio = kwargs.pop("max_aspect_ratio", 1.2)
    min_height_ratio = kwargs.pop("min_height_ratio", 0.25)
    max_height_ratio = kwargs.pop("max_height_ratio", 0.98)

    padding = kwargs.pop("padding", 2)
    connectivity = kwargs.pop("connectivity", 8)

    if kwargs:
        unknown = ", ".join(sorted(kwargs.keys()))
        raise ValueError(f"Unknown segment_characters argument(s): {unknown}")

    if not isinstance(connectivity, int) or connectivity not in (4, 8):
        raise ValueError(f"connectivity must be 4 or 8, got {connectivity!r}.")

    enhanced = enhance_contrast_for_segmentation(
        gray,
        method=enhance_method,
        clip_limit=clip_limit,
        tile_grid_size=tile_grid_size,
    )
    binary = binarize_characters(
        enhanced,
        method=binarize_method,
        invert=invert,
        block_size=block_size,
        c=c,
    )

    num_labels, labels, stats, centroids = cv2.connectedComponentsWithStats(
        binary,
        connectivity=connectivity,
    )

    components: list[dict[str, object]] = []
    for label in range(1, int(num_labels)):
        x, y, w, h, area = stats[label]
        components.append(
            {
                "label_id": int(label),
                "bbox": (int(x), int(y), int(w), int(h)),
                "area": float(area),
                "centroid": (float(centroids[label][0]), float(centroids[label][1])),
            }
        )

    kept_components, rejected_components = filter_character_components(
        components,
        image_shape=binary.shape,
        min_area=min_area,
        max_area_ratio=max_area_ratio,
        min_aspect_ratio=min_aspect_ratio,
        max_aspect_ratio=max_aspect_ratio,
        min_height_ratio=min_height_ratio,
        max_height_ratio=max_height_ratio,
        return_rejected=True,
    )
    ordered_components = sort_components_left_to_right(kept_components)
    characters = extract_character_crops(
        plate_image,
        ordered_components,
        padding=padding,
    )

    # Ensure deterministic left-to-right ordering in the final output.
    characters.sort(key=lambda item: (int(item["bbox"][0]), int(item["bbox"][1])))

    if return_debug:
        labels_vis = _build_labels_visualization(labels)
        debug = {
            "enhanced": enhanced,
            "binary": binary,
            "labels": labels,
            "labels_vis": labels_vis,
            "num_labels": int(num_labels),
            "components_total": len(components),
            "components_kept": len(ordered_components),
            "components_rejected": len(rejected_components),
            "rejected": rejected_components,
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
                "padding": padding,
                "connectivity": connectivity,
            },
        }
        return characters, debug

    return characters
