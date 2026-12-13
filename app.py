from pathlib import Path
import tkinter as tk

from src.gui import FingerprintGUI


def main() -> None:
    default_img = Path(__file__).resolve().parent / "data" / "raw" / "Index_finger.jpeg"
    root = tk.Tk()
    FingerprintGUI(root, default_image=default_img)
    root.mainloop()


if __name__ == "__main__":
    main()