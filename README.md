# Contactless Fingerprint Analyzer

A small desktop project for learning image processing, Python data structures, and record management. It processes contactless fingerprint photos and saves a person's samples on the local computer.

## What it does

- Reads an image, converts it to grayscale, and improves local contrast with CLAHE.
- Crops a fixed region of interest (ROI), then uses adaptive thresholding and morphological cleanup to create a ridge preview.
- Lets you add, view, search, and delete records in a Tkinter window.
- Groups every person's fingerprint samples together in the record list.
- Shows each saved processing stage for a selected sample, from the original photo through the cleaned ridge map.
- Allows 1 to 10 fingerprint samples per person. Deleting a person's final sample is blocked; use **Delete Person** to remove the person and all samples.
- Rejects re-enrolling the exact same image file, based on its SHA-256 file hash.
- Saves record details in `data/records.json` and processed images for each stage in `data/records/`.

The duplicate check detects identical file contents. It does not recognize the same finger in two different photos; that requires a real fingerprint matching algorithm and careful evaluation. The ridge ratio is a simple image statistic, not an identity or match score.

## Requirements

- Python 3.10 or newer
- The dependencies listed in `requirements.txt`

## Setup

From the project folder, create and activate a virtual environment, then install the dependencies:

```powershell
py -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

Run the app from the project folder:

```powershell
python app.py
```

The app stores records locally in the project's `data` folder. Keep a backup of that folder if the records matter; this beginner version does not encrypt biometric images or metadata.

## Project layout

```text
app.py                    Application entry point
src/
  data_structures.py      Record model, validation helpers, ID tree, and JSON/image storage
  gui.py                  Tkinter screens and user interactions
  pipeline.py             OpenCV image-processing pipeline
data/
  raw/                    Example source image
  records.json            Saved record metadata
  records/                Saved processed previews
  outputs/                Example pipeline outputs
requirements.txt          Python dependencies
```

## Notes on the ID tree

The custom binary search tree is included as a learning feature for ordered IDs and traversal. Since IDs are added in increasing order, this simple tree can become unbalanced. A production application would use a balanced tree or a database index instead.
