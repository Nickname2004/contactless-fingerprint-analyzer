from pathlib import Path
import tkinter as tk
from tkinter import filedialog, messagebox, ttk
import cv2
import numpy as np

from src.data_structures import (
    MAX_SAMPLES_PER_PERSON,
    FingerprintEntry,
    IdBST,
    compact_records,
    image_file_hash,
    load_records_store,
    next_sample_number,
    normalize_finger,
    normalize_name,
    person_entries,
    save_records_store,
)
from src.pipeline import process_fingerprint


def to_tk_photo(image: np.ndarray, size: tuple[int, int] = (300, 300)) -> tk.PhotoImage:
    height, width = image.shape[:2]
    scale = min(size[0] / width, size[1] / height)
    target_size = (max(1, int(width * scale)), max(1, int(height * scale)))
    interpolation = cv2.INTER_AREA if scale < 1 else cv2.INTER_NEAREST
    resized = cv2.resize(image, target_size, interpolation=interpolation)
    ok, png_buf = cv2.imencode(".png", resized)
    if not ok:
        raise RuntimeError("Failed to encode image preview.")
    return tk.PhotoImage(data=png_buf.tobytes())


class FingerprintGUI:
    def __init__(
        self,
        root: tk.Tk,
        default_image: Path | None = None,
        store_dir: Path | None = None,
    ) -> None:
        self.root = root
        self.root.title("Contactless Fingerprint Analyzer")
        self.root.geometry("980x600")

        self.default_image = default_image or Path("data/raw/Index_finger.jpeg")
        self.store_dir = store_dir or Path("data")
        self.records_by_id: dict[int, FingerprintEntry] = {}
        self.id_bst = IdBST()
        self.next_id = 1
        self._selected_id: int | None = None
        self._selected_person_name: str | None = None
        self._photo_refs: list[tk.PhotoImage] = []
        self._last_search_note: str = "No ID search run yet."
        self._traversal_mode: str = "inorder"

        self._build_ui()
        self._load_or_seed_records()
        self._refresh_list(self.id_bst.inorder_ids())
        self._update_bst_inspector()
        self.root.protocol("WM_DELETE_WINDOW", self._on_close)

    def _build_ui(self) -> None:
        top_frame = ttk.Frame(self.root, padding=10)
        top_frame.pack(fill=tk.X)

        ttk.Label(top_frame, text="Search ID:").pack(side=tk.LEFT)
        self.id_entry = ttk.Entry(top_frame, width=7)
        self.id_entry.pack(side=tk.LEFT, padx=(4, 8))
        self.id_entry.bind("<Return>", lambda _e: self.search_by_id())

        ttk.Button(top_frame, text="Find ID", command=self.search_by_id).pack(side=tk.LEFT, padx=(0, 12))

        ttk.Label(top_frame, text="Person Name:").pack(side=tk.LEFT)
        self.name_entry = ttk.Entry(top_frame, width=18)
        self.name_entry.pack(side=tk.LEFT, padx=(4, 8))
        self.name_entry.bind("<Return>", lambda _e: self.search_by_name())

        ttk.Button(top_frame, text="Find Name", command=self.search_by_name).pack(side=tk.LEFT, padx=(0, 6))
        ttk.Button(top_frame, text="Show All", command=self.show_all).pack(side=tk.LEFT, padx=(0, 12))
        ttk.Button(top_frame, text="Save Now", command=self._persist_now).pack(side=tk.LEFT, padx=(0, 6))
        ttk.Button(top_frame, text="+ Add Fingerprint", command=self.add_fingerprint_dialog).pack(side=tk.RIGHT)

        main_frame = ttk.Frame(self.root, padding=(10, 0, 10, 6))
        main_frame.pack(fill=tk.BOTH, expand=True)

        left_frame = ttk.Frame(main_frame)
        left_frame.pack(side=tk.LEFT, fill=tk.Y, padx=(0, 12))

        ttk.Label(left_frame, text="Fingerprints (ID | Person | Sample)").pack(anchor=tk.W)
        ttk.Label(left_frame, text="People and Fingerprint Samples").pack(anchor=tk.W)
        self.record_tree = ttk.Treeview(left_frame, show="tree", height=19)
        self.record_tree.column("#0", width=270, stretch=True)
        self.record_tree.pack(fill=tk.BOTH, expand=True, pady=(4, 6))
        self.record_tree.bind("<<TreeviewSelect>>", self._on_select_record)

        action_row = ttk.Frame(left_frame)
        action_row.pack(fill=tk.X)
        ttk.Button(action_row, text="Delete Sample", command=self.delete_selected_sample).pack(
            side=tk.LEFT, expand=True, fill=tk.X, padx=(0, 4)
        )
        ttk.Button(action_row, text="Delete Person", command=self.delete_selected_person).pack(
            side=tk.LEFT, expand=True, fill=tk.X
        )

        right_frame = ttk.Frame(main_frame)
        right_frame.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)

        details_row = ttk.Frame(right_frame)
        details_row.pack(fill=tk.X, pady=(0, 10))
        self.info_label = ttk.Label(details_row, text="Select a fingerprint to inspect.", justify=tk.LEFT)
        self.info_label.pack(side=tk.LEFT, anchor=tk.W, fill=tk.X, expand=True)
        self.step_button = ttk.Button(
            details_row, text="View Processing Steps", command=self._open_steps_viewer, state=tk.DISABLED
        )
        self.step_button.pack(side=tk.RIGHT, padx=(8, 0))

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

        bst_frame = ttk.LabelFrame(self.root, text="BST Inspector", padding=(10, 6))
        bst_frame.pack(fill=tk.X, padx=10, pady=(0, 10))

        bst_controls = ttk.Frame(bst_frame)
        bst_controls.pack(fill=tk.X)

        ttk.Label(bst_controls, text="Traversal:").pack(side=tk.LEFT, padx=(0, 6))
        ttk.Button(
            bst_controls, text="In-Order", command=lambda: self._set_traversal("inorder")
        ).pack(side=tk.LEFT, padx=(0, 4))
        ttk.Button(
            bst_controls, text="Pre-Order", command=lambda: self._set_traversal("preorder")
        ).pack(side=tk.LEFT, padx=(0, 4))
        ttk.Button(
            bst_controls, text="Post-Order", command=lambda: self._set_traversal("postorder")
        ).pack(side=tk.LEFT, padx=(0, 12))

        self.bst_stats_label = ttk.Label(bst_controls, text="")
        self.bst_stats_label.pack(side=tk.LEFT)

        self.bst_detail_label = ttk.Label(bst_frame, text="", justify=tk.LEFT)
        self.bst_detail_label.pack(anchor=tk.W, pady=(4, 0))

    def _set_traversal(self, mode: str) -> None:
        self._traversal_mode = mode
        self._update_bst_inspector()

    def _update_bst_inspector(self) -> None:
        count = len(self.records_by_id)
        height = self.id_bst.height()
        unique_people = len({normalize_name(e.person_name) for e in self.records_by_id.values()})

        if self._traversal_mode == "preorder":
            seq = self.id_bst.preorder_ids()
            label = "Pre-Order IDs"
        elif self._traversal_mode == "postorder":
            seq = self.id_bst.postorder_ids()
            label = "Post-Order IDs"
        else:
            seq = self.id_bst.inorder_ids()
            label = "In-Order IDs"

        self.bst_stats_label.config(
            text=f"Samples: {count}   |   People: {unique_people}   |   BST Height: {height}"
        )
        self.bst_detail_label.config(text=f"{label}: {seq}")

    def _add_record(
        self, person_name: str, finger_label: str, image_path: str, persist: bool = True
    ) -> FingerprintEntry:
        clean_name = " ".join(person_name.strip().split())
        if not clean_name:
            raise ValueError("Person name cannot be empty.")

        clean_finger = normalize_finger(finger_label)
        existing_for_person = person_entries(self.records_by_id, clean_name)
        if len(existing_for_person) >= MAX_SAMPLES_PER_PERSON:
            raise ValueError(f"A person can have at most {MAX_SAMPLES_PER_PERSON} fingerprints.")
        source_hash = image_file_hash(image_path)
        if any(entry.image_hash and entry.image_hash == source_hash for entry in self.records_by_id.values()):
            raise ValueError("This exact image is already enrolled. Choose a different image.")
        sample_num = next_sample_number(self.records_by_id, clean_name)
        canonical_name = existing_for_person[0].person_name if existing_for_person else clean_name

        processed = process_fingerprint(image_path)
        entry = FingerprintEntry(
            finger_id=self.next_id,
            person_name=canonical_name,
            finger_label=clean_finger,
            sample_number=sample_num,
            source_path=image_path,
            ridge_ratio=processed.ridge_ratio,
            roi_gray=processed.roi_gray,
            cleaned_bin=processed.cleaned_bin,
            image_hash=source_hash,
            processing_steps=processed.steps,
        )
        self.records_by_id[entry.finger_id] = entry
        self.id_bst.insert(entry.finger_id)
        self.next_id += 1
        if persist:
            save_records_store(self.records_by_id, self.id_bst, self.next_id, self.store_dir)
        self._update_bst_inspector()
        return entry

    def _load_or_seed_records(self) -> None:
        loaded = load_records_store(self.store_dir)
        if loaded is not None:
            self.records_by_id, self.id_bst, self.next_id = loaded
            return

        if self.default_image.exists():
            self._add_record("Owner", "Right Index", str(self.default_image), persist=False)
            save_records_store(self.records_by_id, self.id_bst, self.next_id, self.store_dir)

    def _persist_now(self) -> None:
        save_records_store(self.records_by_id, self.id_bst, self.next_id, self.store_dir)
        messagebox.showinfo(
            "Saved",
            f"Saved {len(self.records_by_id)} record(s) to {self.store_dir / 'records.json'}.",
        )

    def _on_close(self) -> None:
        try:
            save_records_store(self.records_by_id, self.id_bst, self.next_id, self.store_dir)
        finally:
            self.root.destroy()

    def _refresh_list(self, ids: list[int]) -> None:
        for child in self.record_tree.get_children():
            self.record_tree.delete(child)
        people: dict[str, list[FingerprintEntry]] = {}
        for finger_id in ids:
            entry = self.records_by_id[finger_id]
            people.setdefault(normalize_name(entry.person_name), []).append(entry)

        first_sample_iid = None
        for person_key, entries in people.items():
            display_name = entries[0].person_name
            person_iid = f"person:{person_key}"
            self.record_tree.insert(
                "", tk.END, iid=person_iid,
                text=f"{display_name} ({len(entries)} fingerprint{'s' if len(entries) != 1 else ''})",
                open=True,
            )
            for entry in entries:
                sample_iid = f"finger:{entry.finger_id}"
                self.record_tree.insert(
    person_iid,
    tk.END,
    iid=sample_iid,
    text=f"Sample {entry.sample_number} — {entry.finger_label}",
)
                if first_sample_iid is None:
                    first_sample_iid = sample_iid

        if first_sample_iid is not None:
            self._selected_id = ids[0]
            self._selected_person_name = self.records_by_id[ids[0]].person_name
            self.record_tree.selection_set(first_sample_iid)
            self.record_tree.focus(first_sample_iid)
            self._display_entry(self.records_by_id[ids[0]])
        else:
            self._selected_id = None
            self._selected_person_name = None
            self.step_button.config(state=tk.DISABLED)
            self.info_label.config(text="No matching records found.")
            self.roi_canvas.config(image="")
            self.clean_canvas.config(image="")

    def _on_select_record(self, _event: object) -> None:
        selected = self.record_tree.selection()
        if not selected:
            return
        item_id = selected[0]
        if item_id.startswith("finger:"):
            finger_id = int(item_id.split(":", 1)[1])
            self._selected_id = finger_id
            self._selected_person_name = self.records_by_id[finger_id].person_name
            self._display_entry(self.records_by_id[finger_id])
            return

        person_key = item_id.removeprefix("person:")
        entries = [
            entry for entry in self.records_by_id.values()
            if normalize_name(entry.person_name) == person_key
        ]
        self._selected_id = None
        self._selected_person_name = entries[0].person_name if entries else None
        self.step_button.config(state=tk.DISABLED)
        self.roi_canvas.config(image="")
        self.clean_canvas.config(image="")
        if entries:
            self.info_label.config(
                text=f"{entries[0].person_name} — {len(entries)} fingerprint sample(s). Select a sample to inspect it."
            )
            first_entry = min(entries, key=lambda entry: (entry.sample_number, entry.finger_id))
            first_sample_iid = f"finger:{first_entry.finger_id}"
            self.record_tree.item(item_id, open=True)
            self.record_tree.selection_set(first_sample_iid)
            self.record_tree.focus(first_sample_iid)
            self.record_tree.see(first_sample_iid)
            self._selected_id = first_entry.finger_id
            self._selected_person_name = first_entry.person_name
            self._display_entry(first_entry)

    def _display_entry(self, entry: FingerprintEntry) -> None:
        total_for_person = len(person_entries(self.records_by_id, entry.person_name))
        self.info_label.config(
            text=(
                f"ID: #{entry.finger_id}  |  Name: {entry.person_name}  |  "
                f"Name: {entry.person_name}  |  "
                f"Finger: {entry.finger_label} (Sample {entry.sample_number}, "
                f"{total_for_person}/{MAX_SAMPLES_PER_PERSON} for person)\n"
                f"Source: {Path(entry.source_path).name}  |  Ridge White Ratio: {entry.ridge_ratio:.4f}"
            )
        )
        roi_img = to_tk_photo(entry.roi_gray)
        clean_img = to_tk_photo(entry.cleaned_bin)
        self._photo_refs = [roi_img, clean_img]
        self.roi_canvas.config(image=roi_img)
        self.clean_canvas.config(image=clean_img)
        self.step_button.config(state=tk.NORMAL)

    def _open_steps_viewer(self) -> None:
        if self._selected_id is None:
            return
        entry = self.records_by_id[self._selected_id]
        if not entry.processing_steps:
            messagebox.showinfo("Processing Steps", "No processing steps are available for this sample.")
            return

        window = tk.Toplevel(self.root)
        window.title(f"Processing Steps — {entry.person_name}, Sample {entry.sample_number}")
        window.geometry("900x720")
        window.transient(self.root)
        window.columnconfigure(0, weight=1)
        window.rowconfigure(1, weight=1)

        title = ttk.Label(window, text="", font=("Segoe UI", 12, "bold"))
        title.grid(row=0, column=0, pady=(14, 6))
        image_label = ttk.Label(window)
        image_label.grid(row=1, column=0, sticky="nsew", padx=16, pady=10)
        counter = ttk.Label(window, text="")
        counter.grid(row=2, column=0, pady=4)
        controls = ttk.Frame(window)
        controls.grid(row=3, column=0, pady=(6, 14))
        current_index = 0
        photo_refs: list[tk.PhotoImage] = []

        def show_step(index: int) -> None:
            nonlocal current_index
            current_index = index % len(entry.processing_steps)
            step_name, step_image = entry.processing_steps[current_index]
            photo = to_tk_photo(step_image, size=(840, 560))
            photo_refs[:] = [photo]
            title.config(text=step_name)
            image_label.config(image=photo)
            counter.config(text=f"Step {current_index + 1} of {len(entry.processing_steps)}")

        ttk.Button(controls, text="← Previous", command=lambda: show_step(current_index - 1)).pack(
            side=tk.LEFT, padx=8
        )
        ttk.Button(controls, text="Next →", command=lambda: show_step(current_index + 1)).pack(
            side=tk.LEFT, padx=8
        )
        show_step(0)

    def _apply_compaction_and_save(self) -> None:
        self.records_by_id, self.id_bst, self.next_id = compact_records(self.records_by_id)
        save_records_store(self.records_by_id, self.id_bst, self.next_id, self.store_dir)
        self._update_bst_inspector()
        self.show_all()

    def delete_selected_sample(self) -> None:
        if self._selected_id is None or self._selected_id not in self.records_by_id:
            messagebox.showinfo("No Selection", "Select a fingerprint record first.")
            return

        target = self.records_by_id[self._selected_id]
        entries = person_entries(self.records_by_id, target.person_name)
        if len(entries) <= 1:
            messagebox.showwarning(
                "Minimum 1 Fingerprint Required",
                f"'{target.person_name}' must have at least 1 fingerprint.\n"
                "Use 'Delete Person' if you want to remove this person completely.",
            )
            return

        confirm = messagebox.askyesno(
            "Delete Fingerprint Sample",
            f"Delete sample #{target.sample_number} ({target.finger_label}, ID #{target.finger_id}) "
            f"Delete sample #{target.sample_number} ({target.finger_label}) "
            f"for '{target.person_name}' and re-index remaining records?",
        )
        if not confirm:
            return

        del self.records_by_id[target.finger_id]
        self._apply_compaction_and_save()

    def delete_selected_person(self) -> None:
        if self._selected_person_name is None:
            messagebox.showinfo("No Selection", "Select a record belonging to the person you want to delete.")
            return

        person_name = self._selected_person_name
        entries = person_entries(self.records_by_id, person_name)
        confirm = messagebox.askyesno(
            "Delete Person",
            f"Delete '{person_name}' and all {len(entries)} fingerprint record(s) under their name, "
            "then re-index remaining records?",
        )
        if not confirm:
            return

        for entry in entries:
            del self.records_by_id[entry.finger_id]

        self._apply_compaction_and_save()

    def search_by_id(self) -> None:
        raw = self.id_entry.get().strip()
        if not raw.isdigit():
            messagebox.showwarning("Invalid ID", "Please enter a positive whole number ID (e.g., 1, 2, 3).")
            return
        target_id = int(raw)
        found, path = self.id_bst.search_path(target_id)
        path_str = " -> ".join(f"#{n}" for n in path) if path else "(empty tree)"
        steps = len(path)

        if found and target_id in self.records_by_id:
            self._last_search_note = f"Found #{target_id} via path [{path_str}] ({steps} comparison(s))"
            self._update_bst_inspector()
            self._refresh_list([target_id])
        else:
            self._last_search_note = f"#{target_id} not found after path [{path_str}] ({steps} comparison(s))"
            self._update_bst_inspector()
            self._refresh_list([])

    def search_by_name(self) -> None:
        query = normalize_name(self.name_entry.get())
        if not query:
            self.show_all()
            return
        matches = [
            fid
            for fid in self.id_bst.inorder_ids()
            if query in normalize_name(self.records_by_id[fid].person_name)
        ]
        self._refresh_list(matches)

    def show_all(self) -> None:
        self.id_entry.delete(0, tk.END)
        self.name_entry.delete(0, tk.END)
        self._refresh_list(self.id_bst.inorder_ids())

    def add_fingerprint_dialog(self) -> None:
        dialog = tk.Toplevel(self.root)
        dialog.title(f"Add Fingerprint Record (Next ID: #{self.next_id})")
        dialog.title("Add Fingerprint Record")
        dialog.geometry("430x210")
        dialog.transient(self.root)
        dialog.grab_set()

        ttk.Label(dialog, text="Person Name:").grid(
            row=0, column=0, padx=10, pady=(14, 6), sticky=tk.W
        )
        name_var = tk.StringVar()
        ttk.Entry(dialog, textvariable=name_var, width=28).grid(
            row=0, column=1, padx=10, pady=(14, 6), sticky=tk.W
        )

        ttk.Label(dialog, text="Finger:").grid(
            row=1, column=0, padx=10, pady=6, sticky=tk.W
        )
        finger_var = tk.StringVar(value="Index Finger")
        ttk.Combobox(
            dialog,
            textvariable=finger_var,
            width=25,
            values=[
                "Right Thumb",
                "Right Index",
                "Right Middle",
                "Right Ring",
                "Right Pinky",
                "Left Thumb",
                "Left Index",
                "Left Middle",
                "Left Ring",
                "Left Pinky",
            ],
        ).grid(row=1, column=1, padx=10, pady=6, sticky=tk.W)

        ttk.Label(dialog, text="Fingerprint Image:").grid(
            row=2, column=0, padx=10, pady=6, sticky=tk.W
        )
        path_var = tk.StringVar()
        ttk.Entry(dialog, textvariable=path_var, width=22).grid(
            row=2, column=1, padx=(10, 4), pady=6, sticky=tk.W
        )

        def browse_image() -> None:
            initial_dir = Path("data/raw")
            selected = filedialog.askopenfilename(
                title="Select Fingerprint Photo",
                parent=dialog,
                initialdir=str(initial_dir) if initial_dir.exists() else None,
                filetypes=[("Images", "*.jpg *.jpeg *.png *.bmp"), ("All files", "*.*")],
            )
            if selected:
                path_var.set(selected)

        ttk.Button(dialog, text="Browse", command=browse_image).grid(
            row=2, column=1, padx=(0, 10), pady=6, sticky=tk.E
        )

        def save_new() -> None:
            raw_name = name_var.get().strip()
            if not raw_name:
                messagebox.showwarning("Missing Name", "Please enter a person name.", parent=dialog)
                return

            img_path = path_var.get().strip()
            if not img_path:
                messagebox.showwarning(
                    "Fingerprint Required",
                    "Each person needs at least 1 fingerprint image. Please select an image.",
                    parent=dialog,
                )
                return

            finger_clean = normalize_finger(finger_var.get())
            current_person_count = len(person_entries(self.records_by_id, raw_name))
            if current_person_count >= MAX_SAMPLES_PER_PERSON:
                messagebox.showwarning(
                    "Limit Reached",
                    f"'{raw_name}' already has {MAX_SAMPLES_PER_PERSON} fingerprints.",
                    parent=dialog,
                )
                return

            try:
                entry = self._add_record(raw_name, finger_clean, img_path)
            except Exception as exc:
                messagebox.showerror("Error", str(exc), parent=dialog)
                return

            dialog.destroy()
            self.show_all()
            messagebox.showinfo(
                "Added",
                f"Saved ID #{entry.finger_id} under '{entry.person_name}' "
                f"({entry.finger_label} #{entry.sample_number}).",
                f"Saved {entry.finger_label}, sample {entry.sample_number}, "
                f"under '{entry.person_name}'.",
            )

        ttk.Button(dialog, text="Save Record", command=save_new).grid(
            row=3, column=1, padx=10, pady=14, sticky=tk.E
        )