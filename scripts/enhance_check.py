import cv2
import numpy as np

# Simple data structure: a list of step records (each a dictionary)
pipeline_log = []

img = cv2.imread("Index_finger.jpeg")
if img is None:
    raise FileNotFoundError("Could not load Index_finger.jpeg")

pipeline_log.append({"stage": "load", "shape": img.shape})

# Resize slightly so previewing/processing stays fast
max_width = 800
h, w = img.shape[:2]
if w > max_width:
    scale = max_width / w
    img = cv2.resize(img, (int(w * scale), int(h * scale)))

pipeline_log.append({"stage": "resize", "shape": img.shape})

# Convert to grayscale
gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
pipeline_log.append({"stage": "grayscale", "shape": gray.shape})

# Boost local contrast with CLAHE
clahe = cv2.createCLAHE(clipLimit=2.5, tileGridSize=(8, 8))
enhanced = clahe.apply(gray)
pipeline_log.append({"stage": "clahe", "shape": enhanced.shape})

# Save side-by-side comparison (original grayscale on left, enhanced on right)
comparison = np.hstack((gray, enhanced))
cv2.imwrite("step2_comparison.jpg", comparison)

for entry in pipeline_log:
    print(entry)

print("Saved step2_comparison.jpg")