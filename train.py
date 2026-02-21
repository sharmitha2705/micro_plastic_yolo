from ultralytics import YOLO

# Load the YOLO classification model
model = YOLO("yolov8n-cls.pt")

# Train on dataset folder
model.train(
    data="dataset",      # your dataset folder
    epochs=10,
    imgsz=224
)
