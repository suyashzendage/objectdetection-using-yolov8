from flask import Flask, request, render_template, send_file, url_for
import os
import cv2
import json
from ultralytics import YOLO

app = Flask(__name__)
IMG_DIR = r"D:\internship-el-2025\project3_defectdetection"
app.config['UPLOAD_FOLDER'] = IMG_DIR

# Constants
MODEL_PATH = os.path.join(IMG_DIR, 'runs', 'detect', 'train3', 'weights', 'last.pt')
CONFIDENCE_THRESHOLD = 0.1
COLORS = [(255, 0, 0), (0, 255, 0), (0, 0, 255)]  # Colors for bounding boxes

def load_image(image_path):
    """Load an image from a given path."""
    return cv2.imread(image_path)

def load_model(model_path):
    """Load the YOLO model from the specified path."""
    return YOLO(model_path)

def draw_detections(image, detections, results, threshold=CONFIDENCE_THRESHOLD):
    """Draw bounding boxes and labels on the image for each detection."""
    for detection in detections:
        x1, y1, x2, y2, score, class_id = detection
        if score > threshold:
            color = COLORS[int(class_id) % len(COLORS)]
            cv2.rectangle(image, (int(x1), int(y1)), (int(x2), int(y2)), color, 2)
            label = f"{results[0].names.get(int(class_id), 'UNKNOWN').upper()} {score:.2f}"
            cv2.putText(image, label, (int(x1), int(y1 - 10)), cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)

@app.route("/", methods=["GET", "POST"])
def index():
    uploaded_image = None
    detected_image = None
    detections = []

    if request.method == "POST":
        image_file = request.files.get("image")
        if not image_file:
            return "No image uploaded", 400
        
        image_path = os.path.join(app.config['UPLOAD_FOLDER'], "uploaded_image.png")
        output_image_path = os.path.join(app.config['UPLOAD_FOLDER'], "image_out.png")

        # Save the uploaded image
        image_file.save(image_path)

        try:
            # Load image and model
            image = load_image(image_path)
            model = load_model(MODEL_PATH)

            # Perform object detection
            results = model.predict(image, conf=CONFIDENCE_THRESHOLD)
            detected_boxes = getattr(results[0].boxes, 'data', [])
            detected_boxes = detected_boxes.tolist() if detected_boxes is not None else []

            # Draw detections and collect class names
            draw_detections(image, detected_boxes, results)
            for detection in detected_boxes:
                class_id = int(detection[5])  # Assuming the 6th element is class_id
                class_name = results[0].names.get(class_id, 'UNKNOWN')
                detections.append(class_name.upper())

            # Save the processed image with detections
            cv2.imwrite(output_image_path, image)

            # Prepare image URLs for rendering
            uploaded_image = url_for('uploaded_file', filename="uploaded_image.png")
            detected_image = url_for('uploaded_file', filename="image_out.png")

        except Exception as e:
            return f"Error: {e}", 500

    return render_template("index.html", uploaded_image=uploaded_image, detected_image=detected_image, detection_names=detections)

@app.route('/uploads/<filename>')
def uploaded_file(filename):
    """Serve the uploaded or processed image."""
    return send_file(os.path.join(app.config['UPLOAD_FOLDER'], filename))

if __name__ == "__main__":
    app.run(debug=True)
