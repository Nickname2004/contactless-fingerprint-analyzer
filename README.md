### Short GitHub Repository Description

Contactless fingerprint image-processing pipeline and desktop GUI built with Python, OpenCV, and Tkinter—featuring CLAHE ridge enhancement, ROI extraction, adaptive thresholding, and Binary Search Tree (BST) + hash-map indexing for fast ID and name lookup.

---

### `README.md` (Copy & Paste)

```markdown
# Contactless Fingerprint Analyzer

A modular Python desktop application that enhances contactless smartphone fingerprint photos, extracts clean ridge maps, and indexes fingerprint records using classic data structures (**Binary Search Tree** and **Hash Map**) for fast ID and name lookup.

## Features
- **Contactless Image Processing Pipeline (`src/pipeline.py`)**
  - Automatic image resizing and grayscale conversion
  - Local contrast enhancement using **CLAHE** to bring out ridge details under uneven phone lighting
  - Centered **Region of Interest (ROI)** cropping around the fingertip pad
  - Gaussian smoothing, **adaptive thresholding**, and morphological cleanup (`MORPH_OPEN`) to isolate ridge lines and compute ridge density ratios
- **Data Structures & Indexing (`src/data_structures.py`)**
  - **Binary Search Tree (`IdBST`):** Stores sequential integer fingerprint IDs (`1, 2, 3...`) for ordered traversal (`inorder_ids`) and `O(log n)` average ID lookup
  - **Hash Map (`dict[int, FingerprintEntry]`):** Provides `O(1)` average direct record retrieval by ID
- **Interactive Desktop GUI (`src/gui.py`)**
  - Search records by **ordered ID** or **person name** (case-insensitive substring match)
  - Add new fingerprint photos through a dialog that runs the full pipeline automatically
  - Side-by-side visual inspection of the **Enhanced ROI** and **Cleaned Ridge Map**

## Project Architecture

```text
fingerprint_analyzer/
├── data/
│   ├── raw/                  # Input fingerprint photos
│   └── outputs/              # Intermediate and comparison images
├── scripts/                  # Step-by-step prototype scripts
├── src/
│   ├── __init__.py
│   ├── data_structures.py    # FingerprintEntry dataclass & IdBST implementation
│   ├── gui.py                # Tkinter GUI for search, inspection, and enrollment
│   └── pipeline.py           # OpenCV preprocessing, ROI cropping & ridge extraction
├── app.py                    # Main application entry point
├── requirements.txt          # Python dependencies
└── README.md

```

## Getting Started

### Prerequisites

* Python 3.10+

### Installation

1. Clone the repository:
```bash
git clone [https://github.com/](https://github.com/)<your-username>/fingerprint_analyzer.git
cd fingerprint_analyzer

```


2. Create and activate a virtual environment:
```bash
python -m venv .venv
# Windows PowerShell:
.venv\Scripts\Activate.ps1
# macOS / Linux:
source .venv/bin/activate

```


3. Install dependencies:
```bash
pip install -r requirements.txt

```



### Running the Application

```bash
python app.py

```

## Tech Stack

* **Language:** Python
* **Computer Vision:** OpenCV (`opencv-python`), NumPy
* **GUI:** Tkinter
* **Data Structures:** Custom Binary Search Tree (`IdBST`), Hash Map (`dict`), Python `dataclasses`

```

---

### Quick Commands to Update `requirements.txt`, `README.md`, and Push
```powershell
"opencv-python`nnumpy" | Set-Content -Path .\requirements.txt -Encoding UTF8
git add README.md requirements.txt
git commit -m "Add project README and requirements.txt"
git push

```