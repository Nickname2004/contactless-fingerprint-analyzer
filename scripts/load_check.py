import cv2

img = cv2.imread("index_finger.jpeg")

if img is None:
    print("Could not load index_finger.jpeg. Check the filename and extension.")
else:
    height, width, channels = img.shape
    print(f"Loaded successfully! Width: {width}px, Height: {height}px, Channels: {channels}")