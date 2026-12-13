import cv2
import numpy as np


def main() -> None:
    source_file = "Index_finger.jpeg"
    img = cv2.imread(source_file)
    if img is None:
        raise FileNotFoundError(f"Could not load {source_file}")

    max_width = 800
    h, w = img.shape[:2]
    if w > max_width:
        scale = max_width / w
        img = cv2.resize(img, (int(w * scale), int(h * scale)))

    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    clahe = cv2.createCLAHE(clipLimit=2.5, tileGridSize=(8, 8))
    enhanced = clahe.apply(gray)

    # Same ROI crop as Step 3
    eh, ew = enhanced.shape
    box_size = int(min(eh, ew) * 0.45)
    cx, cy = ew // 2, int(eh * 0.42)
    x1 = max(0, cx - box_size // 2)
    y1 = max(0, cy - box_size // 2)
    x2 = min(ew, x1 + box_size)
    y2 = min(eh, y1 + box_size)

    roi = enhanced[y1:y2, x1:x2]

    # 1. Light smoothing to reduce pixel grain
    blurred = cv2.GaussianBlur(roi, (5, 5), 0)

    # 2. Adaptive threshold to highlight ridge structure
    ridge_binary = cv2.adaptiveThreshold(
        blurred,
        255,
        cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        cv2.THRESH_BINARY,
        blockSize=15,
        C=-3,
    )

    panel = np.hstack((roi, blurred, ridge_binary))
    cv2.imwrite("step4_ridge_panel.jpg", panel)
    print("Saved step4_ridge_panel.jpg (ROI | Blurred | Adaptive Threshold)")


if __name__ == "__main__":
    main()