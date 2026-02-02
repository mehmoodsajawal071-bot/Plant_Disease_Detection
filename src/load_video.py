
import cv2
from ultralytics import YOLO
import os

# Paths (EDIT INPUT ONLY)
INPUT_VIDEO = ""  # use path for video input file
OUTPUT_DIR = "../" # use path for video output file

# Load model
model = YOLO("../weights/best.pt")





# Run inference and SAVE video
model.predict(
    source=INPUT_VIDEO,
    imgsz=640,
    conf=0.1,
    save=True,        # <-- saves labeled video
    project=OUTPUT_DIR,
    name="plant_disease_detection",
    exist_ok=True
)

print("✅ Video saved by YOLO")
