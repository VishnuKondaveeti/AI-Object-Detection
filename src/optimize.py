from ultralytics import YOLO
import argparse

def export_model(model_path="yolov8n.pt", format="onnx"):
    """
    Exports a YOLO PyTorch model to an optimized format (like ONNX or TensorRT)
    to enable low-latency real-time predictions.
    """
    print(f"Loading model: {model_path}")
    # Load the PyTorch model
    model = YOLO(model_path)
    
    print(f"Exporting to {format} format...")
    # Export the model
    # dynamic=True allows variable image sizes
    # simplify=True optimizes the ONNX graph
    path = model.export(format=format, dynamic=True, simplify=True)
    
    print(f"Export complete. Optimized model saved to: {path}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Optimize YOLOv8 Model")
    parser.add_argument("--model", default="yolov8n.pt", help="Path to input PyTorch model")
    parser.add_argument("--format", default="onnx", help="Export format (onnx, engine for TensorRT, etc.)")
    args = parser.parse_args()
    
    export_model(args.model, args.format)
