from dataclasses import dataclass, field
import cv2
import numpy as np


@dataclass
class FingerprintRecord:
    finger_id: str
    source_file: str
    roi_box: tuple[int, int, int, int]  # (x1, y1, x2, y2)
    history: list[dict] = field(default_factory=list)


def main() -> None:
    source_file = "Index_finger.jpeg"
    img = cv2.imread(source_file)
    if img is None:
        raise FileNotFoundError(f"Could not load {source_file}")

    # Resize for consistent working dimensions
    max_width = 800
    h, w = img.shape[:2]
    if w > max_width:
        scale = max_width / w
        img = cv2.resize(img, (int(w * scale), int(h * scale)))

    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    clahe = cv2.createCLAHE(clipLimit=2.5, tileGridSize=(8, 8))
    enhanced = clahe.apply(gray)

    # Crop a centered square ROI around the ridge pattern (adjustable percentages)
    eh, ew = enhanced.shape
    box_size = int(min(eh, ew) * 0.45)
    cx, cy = ew // 2, int(eh * 0.42)  # slightly above vertical center toward fingertip pad

    x1 = max(0, cx - box_size // 2)
    y1 = max(0, cy - box_size // 2)
    x2 = min(ew, x1 + box_size)
    y2 = min(eh, y1 + box_size)

    roi = enhanced[y1:y2, x1:x2]

    # Store structured record in a dictionary (hash map by finger_id)
    records: dict[str, FingerprintRecord] = {}
    rec = FingerprintRecord(
        finger_id="FP-001",
        source_file=source_file,
        roi_box=(x1, y1, x2, y2),
        history=[
            {"step": "load_and_resize", "shape": img.shape},
            {"step": "grayscale_and_clahe", "shape": enhanced.shape},
            {"step": "crop_roi", "shape": roi.shape, "box": (x1, y1, x2, y2)},
        ],
    )
    records[rec.finger_id] = rec

    # Draw ROI box on full enhanced image for visual verification
    vis = cv2.cvtColor(enhanced, cv2.COLOR_GRAY2BGR)
    cv2.rectangle(vis, (x1, y1), (x2, y2), (0, 255, 0), 2)

    cv2.imwrite("step3_roi_box.jpg", vis)
    cv2.imwrite("step3_roi_crop.jpg", roi)

    print("Stored record:", records["FP-001"])
    print("Saved step3_roi_box.jpg and step3_roi_crop.jpg")


if __name__ == "__main__":
    main()