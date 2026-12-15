"""Image preprocessing utilities for license plate detection.

This module contains preprocessing steps used before plate localization.
"""

from __future__ import annotations

import cv2
import numpy as np


def validate_image(image: np.ndarray, name: str = "Input image") -> np.ndarray:
    """Validate that an input is a non-empty NumPy image array.

    Args:
        image (np.ndarray): Candidate image array.
        name (str): Label used in error messages.

    Returns:
        np.ndarray: The validated image, unchanged.

    Raises:
        ValueError: If the image is ``None``, empty, not an ndarray, or has an
            unsupported shape/channel count.
    """
    if image is None:
        raise ValueError(f"{name} is None. Provide a valid NumPy/OpenCV image.")

    if not isinstance(image, np.ndarray):
        raise ValueError(
            f"{name} must be a numpy.ndarray, got {type(image).__name__}."
        )

    if image.size == 0:
        raise ValueError(f"{name} is empty. Provide a non-empty image array.")

    if image.ndim not in (2, 3):
        raise ValueError(
            f"Unsupported shape for {name}: {image.shape}. Expected (H, W) or "
            "(H, W, C)."
        )

    if image.ndim == 3 and image.shape[2] not in (1, 3, 4):
        raise ValueError(
            f"Unsupported shape for {name}: {image.shape}. Expected a grayscale "
            "image (H, W) or a color image with 1, 3 or 4 channels."
        )

    return image


def to_grayscale(image: np.ndarray) -> np.ndarray:
    """Convert an image to grayscale.

    Assumes color images are in BGR format (OpenCV default). If the input is
    already single-channel, a copy is returned.

    Args:
        image (np.ndarray): Input image as a NumPy/OpenCV array. Supported
            shapes are ``(H, W)`` for grayscale images, ``(H, W, 1)`` for
            single-channel arrays and ``(H, W, 3)``/``(H, W, 4)`` for BGR or
            BGRA color images.

    Returns:
        np.ndarray: Grayscale image with shape ``(H, W)`` and dtype ``uint8``.

    Raises:
        ValueError: If ``image`` is None, empty, or has an unsupported shape.

    Example:
        >>> import numpy as np
        >>> img = np.array([[[255, 0, 0]]], dtype=np.uint8)  # BGR pixel
        >>> to_grayscale(img).shape
        (1, 1)
    """
    validate_image(image)

    if image.ndim == 2:
        gray = image.copy()
    elif image.shape[2] == 1:
        gray = image[:, :, 0].copy()
    elif image.shape[2] == 3:
        # OpenCV uses BGR channel order by default.
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    else:  # 4 channels (BGRA).
        gray = cv2.cvtColor(image, cv2.COLOR_BGRA2GRAY)

    if gray.dtype != np.uint8:
        gray = np.clip(gray, 0, 255).astype(np.uint8)

    return gray


def apply_clahe(
    image: np.ndarray,
    clip_limit: float = 2.0,
    tile_grid_size: tuple[int, int] = (8, 8),
) -> np.ndarray:
    """Apply CLAHE (adaptive histogram equalization) to enhance local contrast.

    The input is converted to grayscale first when needed (using
    ``to_grayscale``), because CLAHE is applied to a single intensity channel.

    Args:
        image (np.ndarray): Input image (grayscale or BGR/RGB color).
        clip_limit (float): Contrast clipping threshold for CLAHE. Must be > 0.
        tile_grid_size (tuple[int, int]): Grid size ``(cols, rows)`` used by
            CLAHE tiles. Both values must be positive integers.

    Returns:
        np.ndarray: Contrast-enhanced grayscale image with shape ``(H, W)`` and
        dtype ``uint8``.

    Raises:
        ValueError: If the image is invalid or CLAHE parameters are invalid.
    """
    if not isinstance(clip_limit, (int, float)) or clip_limit <= 0:
        raise ValueError(
            f"clip_limit must be a positive number, got {clip_limit!r}."
        )

    if (
        not isinstance(tile_grid_size, (tuple, list))
        or len(tile_grid_size) != 2
        or not all(
            isinstance(v, int) and not isinstance(v, bool) and v > 0
            for v in tile_grid_size
        )
    ):
        raise ValueError(
            "tile_grid_size must be a tuple/list of two positive integers, "
            f"got {tile_grid_size!r}."
        )

    gray = to_grayscale(image)
    clahe = cv2.createCLAHE(
        clipLimit=float(clip_limit),
        tileGridSize=(int(tile_grid_size[0]), int(tile_grid_size[1])),
    )
    enhanced = clahe.apply(gray)

    if enhanced.dtype != np.uint8:
        enhanced = np.clip(enhanced, 0, 255).astype(np.uint8)

    return enhanced


def apply_bilateral_filter(
    image: np.ndarray,
    d: int = 9,
    sigma_color: float = 75,
    sigma_space: float = 75,
) -> np.ndarray:
    """Reduce image noise while preserving edges using a bilateral filter.

    Bilateral filtering smooths homogeneous regions but keeps strong edges,
    which is useful before plate/character edge detection because it reduces
    noise without blurring license-plate borders as much as linear filters.

    Args:
        image (np.ndarray): Input grayscale or color image.
        d (int): Diameter of each pixel neighborhood. Must be >= 0. If 0,
            OpenCV computes it from ``sigma_space``.
        sigma_color (float): Filter sigma in color/intensity space. Must be >= 0.
        sigma_space (float): Filter sigma in coordinate space. Must be >= 0.

    Returns:
        np.ndarray: Filtered image with the same shape and number of channels as
        the input.

    Raises:
        ValueError: If the image or parameters are invalid.
    """
    validate_image(image)

    if not isinstance(d, int) or isinstance(d, bool) or d < 0:
        raise ValueError(f"d must be an integer >= 0, got {d!r}.")
    if not isinstance(sigma_color, (int, float)) or sigma_color < 0:
        raise ValueError(
            f"sigma_color must be a non-negative number, got {sigma_color!r}."
        )
    if not isinstance(sigma_space, (int, float)) or sigma_space < 0:
        raise ValueError(
            f"sigma_space must be a non-negative number, got {sigma_space!r}."
        )

    filtered = cv2.bilateralFilter(
        image,
        d=d,
        sigmaColor=float(sigma_color),
        sigmaSpace=float(sigma_space),
    )

    # Preserve original channel layout for single-channel (H, W, 1) inputs.
    if image.ndim == 3 and image.shape[2] == 1 and filtered.ndim == 2:
        filtered = filtered[:, :, np.newaxis]

    if filtered.dtype != image.dtype:
        filtered = filtered.astype(image.dtype, copy=False)

    return filtered


def preprocess_image(
    image: np.ndarray,
    use_clahe: bool = True,
    use_bilateral: bool = True,
    clahe_clip_limit: float = 2.0,
    clahe_tile_grid_size: tuple[int, int] = (8, 8),
    bilateral_d: int = 9,
    bilateral_sigma_color: float = 75,
    bilateral_sigma_space: float = 75,
    return_steps: bool = False,
) -> np.ndarray | tuple[np.ndarray, dict[str, object]]:
    """Run the Phase 1 preprocessing pipeline for license plate detection.

    Pipeline: grayscale conversion -> optional CLAHE -> optional bilateral filter.
    Output contract: returns a preprocessed grayscale image ready for plate
    detection ("imagen preprocesada para detección de matrícula").

    Args:
        image (np.ndarray): Input image (BGR/RGB or grayscale).
        use_clahe (bool): Whether to apply CLAHE contrast enhancement.
        use_bilateral (bool): Whether to apply bilateral noise filtering.
        clahe_clip_limit (float): CLAHE clip limit (used when ``use_clahe`` is
            True).
        clahe_tile_grid_size (tuple[int, int]): CLAHE tile grid size.
        bilateral_d (int): Bilateral filter diameter.
        bilateral_sigma_color (float): Bilateral sigma in color space.
        bilateral_sigma_space (float): Bilateral sigma in coordinate space.
        return_steps (bool): If True, also return a dictionary with parameters
            and intermediate images.

    Returns:
        np.ndarray | tuple[np.ndarray, dict[str, object]]: Preprocessed image,
        or ``(preprocessed_image, steps)`` when ``return_steps`` is True.

    Raises:
        ValueError: If inputs/parameters are invalid.
    """
    if not isinstance(use_clahe, bool):
        raise ValueError(
            f"use_clahe must be a boolean, got {type(use_clahe).__name__}."
        )
    if not isinstance(use_bilateral, bool):
        raise ValueError(
            f"use_bilateral must be a boolean, got {type(use_bilateral).__name__}."
        )
    if not isinstance(return_steps, bool):
        raise ValueError(
            f"return_steps must be a boolean, got {type(return_steps).__name__}."
        )

    gray = to_grayscale(image)
    result = gray
    steps: dict[str, object] = {
        "params": {
            "use_clahe": use_clahe,
            "use_bilateral": use_bilateral,
            "clahe_clip_limit": clahe_clip_limit,
            "clahe_tile_grid_size": clahe_tile_grid_size,
            "bilateral_d": bilateral_d,
            "bilateral_sigma_color": bilateral_sigma_color,
            "bilateral_sigma_space": bilateral_sigma_space,
        },
        "gray": gray,
    }

    if use_clahe:
        result = apply_clahe(
            result,
            clip_limit=clahe_clip_limit,
            tile_grid_size=clahe_tile_grid_size,
        )
        steps["clahe"] = result

    if use_bilateral:
        result = apply_bilateral_filter(
            result,
            d=bilateral_d,
            sigma_color=bilateral_sigma_color,
            sigma_space=bilateral_sigma_space,
        )
        steps["bilateral"] = result

    steps["result"] = result

    if return_steps:
        return result, steps
    return result
