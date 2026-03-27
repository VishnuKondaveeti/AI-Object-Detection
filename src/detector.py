import cv2
from ultralytics import YOLO
import time

class RealTimeDetector:
    def __init__(self, model_path="yolov8n.pt"):
        """
        Initialize the real-time detector with a specific model.
        """
        print(f"Loading model: {model_path}")
        self.model = YOLO(model_path)
        self.colors = {} # Cache for distinct colors per class ID

    def get_color(self, class_id):
        if class_id not in self.colors:
            # Generate a distinct color based on class_id
            self.colors[class_id] = (
                int(class_id * 50 % 255), 
                int(class_id * 80 % 255), 
                int(class_id * 110 % 255)
            )
        return self.colors[class_id]

    def process_frame(self, frame):
        """
        Run inference on a single frame and draw bounding boxes.
        """
        start_time = time.time()
        
        # Run inference
        results = self.model(frame, verbose=False)[0]
        
        # Draw bounding boxes
        for box in results.boxes:
            x1, y1, x2, y2 = map(int, box.xyxy[0])
            conf = float(box.conf[0])
            cls_id = int(box.cls[0])
            label = f"{self.model.names[cls_id]}: {conf:.2f}"
            color = self.get_color(cls_id)
            
            # Draw box
            cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
            
            # Draw label background and text
            font = cv2.FONT_HERSHEY_SIMPLEX
            (text_width, text_height), _ = cv2.getTextSize(label, font, 0.5, 1)
            cv2.rectangle(frame, (x1, y1 - text_height - 5), (x1 + text_width, y1), color, -1)
            cv2.putText(frame, label, (x1, y1 - 5), font, 0.5, (255, 255, 255), 1, cv2.LINE_AA)
            
        # Calculate and draw FPS
        fps = 1.0 / (time.time() - start_time)
        cv2.putText(frame, f"FPS: {fps:.1f}", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
        
        return frame
