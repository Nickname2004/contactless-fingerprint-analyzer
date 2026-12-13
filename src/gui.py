from pathlib import Path
import tkinter as tk
from tkinter import filedialog, messagebox, ttk
import cv2
import numpy as np

from src.data_structures import FingerprintEntry, IdBST
from src.pipeline import process_fingerprint


def to_tk_photo(gray_or_bin: np.ndarray, size: tuple[int, int] = (240, 240)) -> tk.PhotoImage:
    resized = cv2.resize(gray_or_bin, size, interpolation=cv2.INTER_NEAREST)
    ok, png_buf = cv2.imencode(".png", resized)
    if not ok:
        raise RuntimeError("Failed to encode image preview.")
    return tk.PhotoImage(data=png_buf.tobytes())


class FingerprintGUI:
    def __init__(self, root: tk.Tk, default_image: Path | None = None) -> None:
        self.root = root
        self.root.title("Fingerprint Analyzer & Search (BST + Hash Index)")
        self.root.geometry("860x540")

        self.default_image = default_image or Path("data/raw/Index_finger.jpeg")
        self.records_by_id: dict[int, FingerprintEntry] = {}
        self.id_bst = IdBST()
        self.next_id = 1
        self._current_list_ids: list[int] = []
        self._photo_refs: list[tk.PhotoImage] = []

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

        left_frame = ttk.Frame(main_frame)
        left_frame.pack(side=tk.LEFT, fill=tk.Y, padx=(0, 12))

        ttk.Label(left_frame, text="Records (ID | Name | Finger)").pack(anchor=tk.W)
        self.listbox = tk.Listbox(left_frame, width=34, height=22)
        self.listbox.pack(fill=tk.Y, expand=True, pady=(4, 0))
        self.listbox.bind("<<ListboxSelect>>", self._on_select_record)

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
        processed = process_fingerprint(image_path)
        entry = FingerprintEntry(
            finger_id=self.next_id,
            person_name=person_name.strip(),
            finger_label=finger_label.strip() or "Finger",
            source_path=image_path,
            ridge_ratio=processed.ridge_ratio,
            roi_gray=processed.roi_gray,
            cleaned_bin=processed.cleaned_bin,
        )
        self.records_by_id[entry.finger_id] = entry
        self.id_bst.insert(entry.finger_id)
        self.next_id += 1
        return entry

    def _seed_initial_record(self) -> None:
        if self.default_image.exists():
            self._add_record("Owner (ID 1)", "Right Index", str(self.default_image))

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
        initial_dir = Path("data/raw")
        file_path = filedialog.askopenfilename(
            title="Select Fingerprint Photo",
            initialdir=str(initial_dir) if initial_dir.exists() else None,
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