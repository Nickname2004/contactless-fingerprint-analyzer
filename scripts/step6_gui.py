from dataclasses import dataclass
from pathlib import Path
import tkinter as tk
from tkinter import filedialog, messagebox, ttk
import cv2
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
    """Binary Search Tree storing ordered integer fingerprint IDs (1, 2, 3...)."""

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
        ids: list[int] = []
        self._inorder_rec(self.root, ids)
        return ids

    def _inorder_rec(self, node: BSTNode | None, ids: list[int]) -> None:
        if node is None:
            return
        self._inorder_rec(node.left, ids)
        ids.append(node.finger_id)
        self._inorder_rec(node.right, ids)


def process_fingerprint_image(image_path: str) -> tuple[np.ndarray, np.ndarray, float]:
    """Runs Steps 2–5 pipeline: resize, grayscale, CLAHE, ROI crop, threshold, cleanup."""
    img = cv2.imread(image_path)
    if img is None:
        raise ValueError(f"Could not read image: {image_path}")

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

    kernel = np.ones((2, 2), np.uint8)
    cleaned = cv2.morphologyEx(ridge_binary, cv2.MORPH_OPEN, kernel)
    ridge_ratio = float(np.count_nonzero(cleaned)) / float(cleaned.size)
    return roi, cleaned, ridge_ratio


def to_tk_photo(gray_or_bin: np.ndarray, size: tuple[int, int] = (240, 240)) -> tk.PhotoImage:
    """Converts a 2D OpenCV grayscale/binary array into a Tkinter PhotoImage via PNG bytes."""
    resized = cv2.resize(gray_or_bin, size, interpolation=cv2.INTER_NEAREST)
    ok, png_buf = cv2.imencode(".png", resized)
    if not ok:
        raise RuntimeError("Failed to encode image preview.")
    return tk.PhotoImage(data=png_buf.tobytes())


class FingerprintGUI:
    def __init__(self, root: tk.Tk) -> None:
        self.root = root
        self.root.title("Fingerprint Analyzer & Search (BST + Hash Index)")
        self.root.geometry("860x540")

        self.records_by_id: dict[int, FingerprintEntry] = {}
        self.id_bst = IdBST()
        self.next_id = 1
        self._photo_refs: list[tk.PhotoImage] = []  # prevent garbage collection

        self._build_ui()
        self._seed_initial_record()
        self._refresh_list(self.id_bst.inorder_ids())

    def _build_ui(self) -> None:
        top_frame = ttk.Frame(self.root, padding=10)
        top_frame.pack(fill=tk.X)

        ttk.Label(top_frame, text="Search ID:").pack(side=tk.LEFT)
        self.id_entry = ttk.Entry(top_frame, width=8)
        self.id_entry.pack(side=tk.LEFT, padx=(4, 8))
        self.id_entry.bind("<Return>", lambda _e: self.search_by_id())

        ttk.Button(top_frame, text="Find ID", command=self.search_by_id).pack(side=tk.LEFT, padx=(0, 14))

        ttk.Label(top_frame, text="Search Name:").pack(side=tk.LEFT)
        self.name_entry = ttk.Entry(top_frame, width=20)
        self.name_entry.pack(side=tk.LEFT, padx=(4, 8))
        self.name_entry.bind("<Return>", lambda _e: self.search_by_name())

        ttk.Button(top_frame, text="Find Name", command=self.search_by_name).pack(side=tk.LEFT, padx=(0, 6))
        ttk.Button(top_frame, text="Show All (In-Order)", command=self.show_all).pack(side=tk.LEFT, padx=(0, 14))
        ttk.Button(top_frame, text="+ Add Fingerprint", command=self.add_fingerprint_dialog).pack(side=tk.RIGHT)

        main_frame = ttk.Frame(self.root, padding=(10, 0, 10, 10))
        main_frame.pack(fill=tk.BOTH, expand=True)

        # Left column: listbox of matching / ordered records
        left_frame = ttk.Frame(main_frame)
        left_frame.pack(side=tk.LEFT, fill=tk.Y, padx=(0, 12))

        ttk.Label(left_frame, text="Records (ID | Name | Finger)").pack(anchor=tk.W)
        self.listbox = tk.Listbox(left_frame, width=34, height=22)
        self.listbox.pack(fill=tk.Y, expand=True, pady=(4, 0))
        self.listbox.bind("<<ListboxSelect>>", self._on_select_record)

        # Right column: details + side-by-side ROI and cleaned ridge preview
        right_frame = ttk.Frame(main_frame)
        right_frame.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)

        self.info_label = ttk.Label(right_frame, text="Select a record to inspect.", justify=tk.LEFT)
        self.info_label.pack(anchor=tk.W, pady=(0, 10))

        preview_frame = ttk.Frame(right_frame)
        preview_frame.pack(fill=tk.BOTH, expand=True)

        roi_box = ttk.LabelFrame(preview_frame, text="Enhanced ROI", padding=6)
        roi_box.pack(side=tk.LEFT, padx=(0, 12))
        self.roi_canvas = ttk.Label(roi_box)
        self.roi_canvas.pack()

        clean_box = ttk.LabelFrame(preview_frame, text="Cleaned Ridge Map", padding=6)
        clean_box.pack(side=tk.LEFT)
        self.clean_canvas = ttk.Label(clean_box)
        self.clean_canvas.pack()

    def _add_record(self, person_name: str, finger_label: str, image_path: str) -> FingerprintEntry:
        roi, cleaned, ratio = process_fingerprint_image(image_path)
        entry = FingerprintEntry(
            finger_id=self.next_id,
            person_name=person_name.strip(),
            finger_label=finger_label.strip() or "Finger",
            source_path=image_path,
            ridge_ratio=ratio,
            roi_gray=roi,
            cleaned_bin=cleaned,
        )
        self.records_by_id[entry.finger_id] = entry
        self.id_bst.insert(entry.finger_id)
        self.next_id += 1
        return entry

    def _seed_initial_record(self) -> None:
        default_img = Path("Index_finger.jpeg")
        if default_img.exists():
            self._add_record("Owner (ID 1)", "Right Index", str(default_img))

    def _refresh_list(self, ids: list[int]) -> None:
        self.listbox.delete(0, tk.END)
        self._current_list_ids = ids
        for fid in ids:
            rec = self.records_by_id[fid]
            self.listbox.insert(tk.END, f"#{rec.finger_id}  |  {rec.person_name}  ({rec.finger_label})")

        if ids:
            self.listbox.selection_set(0)
            self._display_entry(self.records_by_id[ids[0]])
        else:
            self.info_label.config(text="No matching records found.")
            self.roi_canvas.config(image="")
            self.clean_canvas.config(image="")

    def _on_select_record(self, _event: object) -> None:
        sel = self.listbox.curselection()
        if not sel:
            return
        idx = sel[0]
        if 0 <= idx < len(self._current_list_ids):
            fid = self._current_list_ids[idx]
            self._display_entry(self.records_by_id[fid])

    def _display_entry(self, entry: FingerprintEntry) -> None:
        self.info_label.config(
            text=(
                f"ID: #{entry.finger_id}   |   Name: {entry.person_name}   |   Finger: {entry.finger_label}\n"
                f"Source: {Path(entry.source_path).name}   |   Ridge White Ratio: {entry.ridge_ratio:.4f}"
            )
        )
        roi_img = to_tk_photo(entry.roi_gray)
        clean_img = to_tk_photo(entry.cleaned_bin)
        self._photo_refs = [roi_img, clean_img]
        self.roi_canvas.config(image=roi_img)
        self.clean_canvas.config(image=clean_img)

    def search_by_id(self) -> None:
        raw = self.id_entry.get().strip()
        if not raw.isdigit():
            messagebox.showwarning("Invalid ID", "Please enter a positive whole number ID (e.g., 1, 2, 3).")
            return
        target_id = int(raw)
        if self.id_bst.search(target_id) and target_id in self.records_by_id:
            self._refresh_list([target_id])
        else:
            self._refresh_list([])

    def search_by_name(self) -> None:
        query = self.name_entry.get().strip().lower()
        if not query:
            self.show_all()
            return
        matches = [
            fid
            for fid in self.id_bst.inorder_ids()
            if query in self.records_by_id[fid].person_name.lower()
        ]
        self._refresh_list(matches)

    def show_all(self) -> None:
        self.id_entry.delete(0, tk.END)
        self.name_entry.delete(0, tk.END)
        self._refresh_list(self.id_bst.inorder_ids())

    def add_fingerprint_dialog(self) -> None:
        file_path = filedialog.askopenfilename(
            title="Select Fingerprint Photo",
            filetypes=[("Images", "*.jpg *.jpeg *.png *.bmp"), ("All files", "*.*")],
        )
        if not file_path:
            return

        dialog = tk.Toplevel(self.root)
        dialog.title(f"New Fingerprint Record (Next ID: #{self.next_id})")
        dialog.geometry("340x160")
        dialog.transient(self.root)
        dialog.grab_set()

        ttk.Label(dialog, text="Person Name:").grid(row=0, column=0, padx=10, pady=(14, 6), sticky=tk.W)
        name_var = tk.StringVar()
        ttk.Entry(dialog, textvariable=name_var, width=26).grid(row=0, column=1, padx=10, pady=(14, 6))

        ttk.Label(dialog, text="Finger (e.g., Left Thumb):").grid(row=1, column=0, padx=10, pady=6, sticky=tk.W)
        finger_var = tk.StringVar(value="Index Finger")
        ttk.Entry(dialog, textvariable=finger_var, width=26).grid(row=1, column=1, padx=10, pady=6)

        def save_new() -> None:
            person = name_var.get().strip()
            if not person:
                messagebox.showwarning("Missing Name", "Please enter a name.", parent=dialog)
                return
            try:
                entry = self._add_record(person, finger_var.get(), file_path)
            except Exception as exc:
                messagebox.showerror("Processing Error", str(exc), parent=dialog)
                return
            dialog.destroy()
            self.show_all()
            messagebox.showinfo("Added", f"Saved under ID #{entry.finger_id} ({entry.person_name}).")

        ttk.Button(dialog, text="Save Record", command=save_new).grid(row=2, column=1, padx=10, pady=14, sticky=tk.E)


def main() -> None:
    root = tk.Tk()
    FingerprintGUI(root)
    root.mainloop()


if __name__ == "__main__":
    main()