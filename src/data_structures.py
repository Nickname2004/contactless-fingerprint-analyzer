from dataclasses import dataclass
import numpy as np


@dataclass
class FingerprintEntry:
    finger_id: int
    person_name: str
    finger_label: str
    source_path: str
    ridge_ratio: float
    roi_gray: np.ndarray
    cleaned_bin: np.ndarray


@dataclass
class BSTNode:
    finger_id: int
    left: "BSTNode | None" = None
    right: "BSTNode | None" = None


class IdBST:
    """Binary Search Tree indexing sequential integer fingerprint IDs."""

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

    def search(self, finger_id: int) -> bool:
        curr = self.root
        while curr is not None:
            if finger_id == curr.finger_id:
                return True
            curr = curr.left if finger_id < curr.finger_id else curr.right
        return False

    def inorder_ids(self) -> list[int]:
        ordered: list[int] = []
        self._inorder_rec(self.root, ordered)
        return ordered

    def _inorder_rec(self, node: BSTNode | None, ordered: list[int]) -> None:
        if node is None:
            return
        self._inorder_rec(node.left, ordered)
        ordered.append(node.finger_id)
        self._inorder_rec(node.right, ordered)
