pip3 install -q ultralytics

from ultralytics import YOLO

import torch
import random
import cv2
import matplotlib.pyplot as plt
from pathlib import Path

# Load trained model
model = YOLO("../weights/best.pt")

# Test images directory (FIXED)
TEST_IMG_DIR = Path("../datasets/plant.v1i.yolov11/test/images")  #use own path for img

# Get 10 random test images
test_imgs = list(TEST_IMG_DIR.glob("*.jpg"))
sample_imgs = random.sample(test_imgs, min(10, len(test_imgs)))

for img_path in sample_imgs:
    # Load image
    img = cv2.imread(str(img_path))
    img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

    # Run YOLO inference
    results = model.predict(img_rgb, imgsz=640, conf=0.1)

    # Draw boxes and labels
    annotated = results[0].plot()

    # Visualize
    plt.figure(figsize=(8, 6))
    plt.imshow(annotated)
    plt.axis("off")
    plt.title(img_path.name)
    plt.show()
