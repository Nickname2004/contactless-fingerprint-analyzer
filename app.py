from pathlib import Path
import tkinter as tk

from src.gui import FingerprintGUI


def main() -> None:
    project_dir = Path(__file__).resolve().parent
    default_img = project_dir / "data" / "raw" / "Index_finger.jpeg"
    root = tk.Tk()
    FingerprintGUI(root, default_image=default_img, store_dir=project_dir / "data")
    root.mainloop()


if __name__ == "__main__":
    main()
