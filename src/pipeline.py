from dataclasses import dataclass
import cv2
import numpy as np


@dataclass(frozen=True)
class PipelineConfig:
    max_width: int = 800
    clahe_clip_limit: float = 2.5
    clahe_grid_size: tuple[int, int] = (8, 8)
    roi_ratio: float = 0.45
    roi_center_x_ratio: float = 0.50
    roi_center_y_ratio: float = 0.42
    blur_kernel: tuple[int, int] = (5, 5)
    thresh_block_size: int = 15
    thresh_c: int = -3
    morph_kernel_size: tuple[int, int] = (2, 2)


@dataclass
class ProcessedFingerprint:
    steps: list[tuple[str, np.ndarray]]
    gray: np.ndarray
    enhanced: np.ndarray
    roi_box: tuple[int, int, int, int]
    roi_gray: np.ndarray
    cleaned_bin: np.ndarray
    ridge_ratio: float


def process_fingerprint(
    image_path: str, config: PipelineConfig | None = None
) -> ProcessedFingerprint:
    cfg = config or PipelineConfig()
    original = cv2.imread(image_path, cv2.IMREAD_COLOR)
    if original is None:
        raise ValueError(f"Could not load image from: {image_path}")

    img = original.copy()
    h, w = img.shape[:2]
    if w > cfg.max_width:
        scale = cfg.max_width / w
        img = cv2.resize(img, (int(w * scale), int(h * scale)))

    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    clahe = cv2.createCLAHE(
        clipLimit=cfg.clahe_clip_limit, tileGridSize=cfg.clahe_grid_size
    )
    enhanced = clahe.apply(gray)

    eh, ew = enhanced.shape
    box_size = int(min(eh, ew) * cfg.roi_ratio)
    cx = int(ew * cfg.roi_center_x_ratio)
    cy = int(eh * cfg.roi_center_y_ratio)

    x1 = max(0, cx - box_size // 2)
    y1 = max(0, cy - box_size // 2)
    x2 = min(ew, x1 + box_size)
    y2 = min(eh, y1 + box_size)

    roi_gray = enhanced[y1:y2, x1:x2]
    blurred = cv2.GaussianBlur(roi_gray, cfg.blur_kernel, 0)
    ridge_binary = cv2.adaptiveThreshold(
        blurred,
        255,
        cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        cv2.THRESH_BINARY,
        blockSize=cfg.thresh_block_size,
        C=cfg.thresh_c,
    )

    kernel = np.ones(cfg.morph_kernel_size, np.uint8)
    cleaned_bin = cv2.morphologyEx(ridge_binary, cv2.MORPH_OPEN, kernel)
    ridge_ratio = float(np.count_nonzero(cleaned_bin)) / float(cleaned_bin.size)

    steps = [
        ("Original Photo", original),
        ("Resized Photo", img),
        ("Grayscale", gray),
        ("Contrast Enhanced", enhanced),
        ("ROI Location", _draw_roi_box(enhanced, x1, y1, x2, y2)),
        ("Cropped ROI", roi_gray),
        ("Gaussian Blur", blurred),
        ("Adaptive Threshold", ridge_binary),
        ("Cleaned Ridge Map", cleaned_bin),
    ]

    return ProcessedFingerprint(
        steps=steps,
        gray=gray,
        enhanced=enhanced,
        roi_box=(x1, y1, x2, y2),
        roi_gray=roi_gray,
        cleaned_bin=cleaned_bin,
        ridge_ratio=ridge_ratio,
    )


def _draw_roi_box(
    enhanced: np.ndarray, x1: int, y1: int, x2: int, y2: int
) -> np.ndarray:
    """Return an enhanced image with the selected region outlined."""
    preview = cv2.cvtColor(enhanced, cv2.COLOR_GRAY2BGR)
    cv2.rectangle(preview, (x1, y1), (x2 - 1, y2 - 1), (0, 255, 0), 2)
    return preview
