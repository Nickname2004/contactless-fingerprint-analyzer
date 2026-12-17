"""Fingerprint record models, validation helpers, and ID indexing."""

from dataclasses import dataclass, field
import hashlib
import json
from pathlib import Path

import cv2
import numpy as np

MAX_SAMPLES_PER_PERSON = 10


@dataclass
class FingerprintEntry:
    finger_id: int
    person_name: str
    finger_label: str
    sample_number: int
    source_path: str
    ridge_ratio: float
    roi_gray: np.ndarray
    cleaned_bin: np.ndarray
    image_hash: str = ""
    processing_steps: list[tuple[str, np.ndarray]] = field(default_factory=list)


@dataclass
class BSTNode:
    finger_id: int
    left: "BSTNode | None" = None
    right: "BSTNode | None" = None


class IdBST:
    """Binary search tree used to demonstrate ordered ID lookup and traversal."""

    def __init__(self) -> None:
        self.root: BSTNode | None = None

    def insert(self, finger_id: int) -> None:
        self.root = self._insert_rec(self.root, finger_id)

    def _insert_rec(self, node: BSTNode | None, finger_id: int) -> BSTNode:
        if node is None:
            return BSTNode(finger_id=finger_id)
        if finger_id < node.finger_id:
            node.left = self._insert_rec(node.left, finger_id)
        elif finger_id > node.finger_id:
            node.right = self._insert_rec(node.right, finger_id)
        return node

    def search_path(self, finger_id: int) -> tuple[bool, list[int]]:
        path: list[int] = []
        current = self.root
        while current is not None:
            path.append(current.finger_id)
            if finger_id == current.finger_id:
                return True, path
            current = current.left if finger_id < current.finger_id else current.right
        return False, path

    def inorder_ids(self) -> list[int]:
        return self._traverse("inorder")

    def preorder_ids(self) -> list[int]:
        return self._traverse("preorder")

    def postorder_ids(self) -> list[int]:
        return self._traverse("postorder")

    def _traverse(self, order: str) -> list[int]:
        result: list[int] = []

        def visit(node: BSTNode | None) -> None:
            if node is None:
                return
            if order == "preorder":
                result.append(node.finger_id)
            visit(node.left)
            if order == "inorder":
                result.append(node.finger_id)
            visit(node.right)
            if order == "postorder":
                result.append(node.finger_id)

        visit(self.root)
        return result

    def height(self) -> int:
        def measure(node: BSTNode | None) -> int:
            if node is None:
                return 0
            return 1 + max(measure(node.left), measure(node.right))

        return measure(self.root)


def normalize_name(name: str) -> str:
    """Return a comparison form while preserving display spelling elsewhere."""
    return " ".join(name.strip().split()).casefold()


def normalize_finger(label: str) -> str:
    cleaned = " ".join(label.strip().split())
    return cleaned.title() if cleaned else "Index Finger"


def person_entries(
    records_by_id: dict[int, FingerprintEntry], person_name: str
) -> list[FingerprintEntry]:
    target = normalize_name(person_name)
    return [entry for entry in records_by_id.values() if normalize_name(entry.person_name) == target]


def next_sample_number(
    records_by_id: dict[int, FingerprintEntry], person_name: str
) -> int:
    used = {entry.sample_number for entry in person_entries(records_by_id, person_name)}
    for number in range(1, MAX_SAMPLES_PER_PERSON + 1):
        if number not in used:
            return number
    raise ValueError(f"A person can have at most {MAX_SAMPLES_PER_PERSON} fingerprints.")


def image_file_hash(image_path: str | Path) -> str:
    """Hash original file bytes to reject enrolling the same image twice."""
    digest = hashlib.sha256()
    with Path(image_path).open("rb") as image_file:
        for chunk in iter(lambda: image_file.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def compact_records(
    records_by_id: dict[int, FingerprintEntry],
) -> tuple[dict[int, FingerprintEntry], IdBST, int]:
    """Re-index records contiguously after a deletion and rebuild the ID tree."""
    compacted: dict[int, FingerprintEntry] = {}
    tree = IdBST()
    sample_counts: dict[str, int] = {}
    for new_id, entry in enumerate(sorted(records_by_id.values(), key=lambda item: item.finger_id), 1):
        entry.finger_id = new_id
        person_key = normalize_name(entry.person_name)
        sample_counts[person_key] = sample_counts.get(person_key, 0) + 1
        entry.sample_number = sample_counts[person_key]
        compacted[new_id] = entry
        tree.insert(new_id)
    return compacted, tree, len(compacted) + 1


def save_records_store(
    records_by_id: dict[int, FingerprintEntry], id_bst: IdBST, next_id: int, store_dir: Path
) -> None:
    """Save record metadata and processed images in the project data folder."""
    images_dir = store_dir / "records"
    images_dir.mkdir(parents=True, exist_ok=True)
    active_ids = set(id_bst.inorder_ids())

    for image_file in images_dir.glob("*_*.png"):
        prefix = image_file.stem.split("_", 1)[0]
        if prefix.isdigit() and int(prefix) not in active_ids:
            image_file.unlink(missing_ok=True)

    saved_records = []
    for finger_id in id_bst.inorder_ids():
        entry = records_by_id[finger_id]
        roi_path = f"records/{finger_id}_roi.png"
        cleaned_path = f"records/{finger_id}_cleaned.png"
        if not cv2.imwrite(str(store_dir / roi_path), entry.roi_gray):
            raise OSError(f"Could not save image: {roi_path}")
        if not cv2.imwrite(str(store_dir / cleaned_path), entry.cleaned_bin):
            raise OSError(f"Could not save image: {cleaned_path}")
        saved_steps = []
        for step_number, (label, image) in enumerate(entry.processing_steps):
            if label == "Cropped ROI":
                step_path = roi_path
            elif label == "Cleaned Ridge Map":
                step_path = cleaned_path
            else:
                step_path = f"records/{finger_id}_step_{step_number}.png"
                if not cv2.imwrite(str(store_dir / step_path), image):
                    raise OSError(f"Could not save image: {step_path}")
            saved_steps.append({"label": label, "image": step_path})
        saved_records.append({
            "finger_id": entry.finger_id,
            "person_name": entry.person_name,
            "finger_label": entry.finger_label,
            "sample_number": entry.sample_number,
            "source_path": entry.source_path,
            "ridge_ratio": entry.ridge_ratio,
            "image_hash": entry.image_hash,
            "roi_image": roi_path,
            "cleaned_image": cleaned_path,
            "processing_steps": saved_steps,
        })

    payload = {"next_id": next_id, "records": saved_records}
    (store_dir / "records.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")


def load_records_store(
    store_dir: Path,
) -> tuple[dict[int, FingerprintEntry], IdBST, int] | None:
    """Load saved records, skipping entries whose image files are unavailable."""
    json_path = store_dir / "records.json"
    if not json_path.exists():
        return None

    data = json.loads(json_path.read_text(encoding="utf-8"))
    records: dict[int, FingerprintEntry] = {}
    tree = IdBST()
    for item in data.get("records", []):
        finger_id = int(item["finger_id"])
        roi = cv2.imread(str(store_dir / item["roi_image"]), cv2.IMREAD_GRAYSCALE)
        cleaned = cv2.imread(str(store_dir / item["cleaned_image"]), cv2.IMREAD_GRAYSCALE)
        if roi is None or cleaned is None:
            continue
        entry = FingerprintEntry(
            finger_id=finger_id,
            person_name=str(item["person_name"]),
            finger_label=str(item["finger_label"]),
            sample_number=int(item.get("sample_number", 1)),
            source_path=str(item.get("source_path", "")),
            ridge_ratio=float(item["ridge_ratio"]),
            roi_gray=roi,
            cleaned_bin=cleaned,
            image_hash=str(item.get("image_hash", "")),
        )
        for step in item.get("processing_steps", []):
            image = cv2.imread(str(store_dir / step["image"]), cv2.IMREAD_UNCHANGED)
            if image is not None:
                entry.processing_steps.append((str(step["label"]), image))
        source_file = Path(entry.source_path) if entry.source_path else None
        if source_file and not source_file.is_file():
            source_file = store_dir / "raw" / source_file.name
        if not entry.processing_steps and source_file and source_file.is_file():
            try:
                from src.pipeline import process_fingerprint

                entry.processing_steps = process_fingerprint(str(source_file)).steps
            except (OSError, ValueError):
                pass
        if not entry.processing_steps:
            entry.processing_steps = [
                ("Cropped ROI", entry.roi_gray),
                ("Cleaned Ridge Map", entry.cleaned_bin),
            ]
        if not entry.image_hash and source_file and source_file.is_file():
            try:
                entry.image_hash = image_file_hash(source_file)
            except OSError:
                pass
        records[finger_id] = entry
        tree.insert(finger_id)

    sample_counts: dict[str, int] = {}
    for entry in sorted(records.values(), key=lambda item: item.finger_id):
        person_key = normalize_name(entry.person_name)
        sample_counts[person_key] = sample_counts.get(person_key, 0) + 1
        entry.sample_number = sample_counts[person_key]

    fallback_id = max(records, default=0) + 1
    next_id = max(int(data.get("next_id", fallback_id)), fallback_id)
    return records, tree, next_id
