🛠 Object Detection Using YOLO
📌 Project Overview
This project demonstrates an Object Detection system built with YOLO (You Only Look Once) for detecting defects in objects.
The provided example detects Tail Damage in a screw. The system supports image uploads via a simple web interface, processes them using a trained YOLO model, and returns the detection results with bounding boxes and labels.

🚀 Features
Upload & Detect: Upload an image for object detection.

Real-Time Processing: YOLO model identifies objects and defects instantly.

Visualization: Bounding boxes with labels drawn on detected objects.

Web Interface: Simple and clean UI for easy interaction.

Custom Trained Model: Model trained on domain-specific defect categories.

🔍 Running the Web App
python app.py
Then open your browser and visit:
http://127.0.0.1:5000

🛡 Requirements
Python 3.8+
Flask
ultralytics (YOLOv8)
OpenCV
Pillow
