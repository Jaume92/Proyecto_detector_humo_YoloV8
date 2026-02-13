from ultralytics import YOLO
import cv2

print("Loading model...")
model = YOLO("models/weights/best.pt")

print("Starting webcam...")
results = model.predict(
    source=0,
    show=True,
    conf=0.8,
    stream=True
)

for r in results:
    pass
