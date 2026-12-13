from dataclasses import dataclass
import cv2
import numpy as np


@dataclass
class PrintNode:
    key: float          # e.g., ridge foreground ratio (0.0 to 1.0)
    finger_id: str
    source_file: str
    left: "PrintNode | None" = None
    right: "PrintNode | None" = None


class PrintBST:
    def __init__(self) -> None:
        self.root: PrintNode | None = None

    def insert(self, key: float, finger_id: str, source_file: str) -> None:
        self.root = self._insert_rec(self.root, key, finger_id, source_file)

    def _insert_rec(
        self, node: PrintNode | None, key: float, finger_id: str, source_file: str
    ) -> PrintNode:
        if node is None:
            return PrintNode(key=key, finger_id=finger_id, source_file=source_file)
        if key < node.key:
            node.left = self._insert_rec(node.left, key, finger_id, source_file)
        else:
            node.right = self._insert_rec(node.right, key, finger_id, source_file)
        return node

    def inorder(self) -> list[tuple[str, float]]:
        result: list[tuple[str, float]] = []
        self._inorder_rec(self.root, result)
        return result

    def _inorder_rec(self, node: PrintNode | None, result: list[tuple[str, float]]) -> None:
        if node is None:
            return
        self._inorder_rec(node.left, result)
        result.append((node.finger_id, round(node.key, 4)))
        self._inorder_rec(node.right, result)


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

    eh, ew = enhanced.shape
    box_size = int(min(eh, ew) * 0.45)
    cx, cy = ew // 2, int(eh * 0.42)
    x1, y1 = max(0, cx - box_size // 2), max(0, cy - box_size // 2)
    x2, y2 = min(ew, x1 + box_size), min(eh, y1 + box_size)
    roi = enhanced[y1:y2, x1:x2]

    blurred = cv2.GaussianBlur(roi, (5, 5), 0)
    ridge_binary = cv2.adaptiveThreshold(
        blurred,
        255,
        cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        cv2.THRESH_BINARY,
        blockSize=15,
        C=-3,
    )

    # Small morphological cleanup using a 2x2 kernel
    kernel = np.ones((2, 2), np.uint8)
    cleaned = cv2.morphologyEx(ridge_binary, cv2.MORPH_OPEN, kernel)

    # Compute a simple numeric metric: fraction of white pixels in cleaned ROI
    white_ratio = float(np.count_nonzero(cleaned)) / float(cleaned.size)

    tree = PrintBST()
    tree.insert(white_ratio, "FP-001", source_file)

    cv2.imwrite("step5_cleaned_roi.jpg", cleaned)
    print(f"Saved step5_cleaned_roi.jpg | Ridge white ratio: {white_ratio:.4f}")
    print("BST in-order traversal:", tree.inorder())


if __name__ == "__main__":
    main()