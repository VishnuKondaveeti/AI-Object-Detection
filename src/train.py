import os
from ultralytics import YOLO

def train_finetune_model():
    """
    Downloads a dataset and fine-tunes a pre-trained YOLOv8 model.
    """
    # 1. Load a pre-trained model to start
    print("Loading a pre-trained YOLOv8 model for fine-tuning...")
    model = YOLO("yolov8n.pt") 
    
    # 2. Train the model
    # We will use the 'coco8.yaml' dataset for testing (very fast), or 
    # 'coco128.yaml' / 'visdrone.yaml' for a larger dataset.
    # The ultralytics library will automatically download the dataset if it's missing.
    dataset_yaml = "coco8.yaml"  # Using coco8 (tiny subset) for a quick demonstration. Change to coco128.yaml for more data.
    
    print(f"Starting fine-tuning on {dataset_yaml} dataset...")
    
    results = model.train(
        data=dataset_yaml,
        epochs=10,       # Start with 10 epochs for demonstration
        imgsz=640,       # Image size
        batch=16,        # Batch size
        device="cpu",    # Change to 0 if you have an NVIDIA GPU
        augment=True,    # Apply built-in data augmentations
        name="finetuned_model"
    )
    
    print("Training complete! Model saved to 'runs/detect/finetuned_model/weights/best.pt'")

if __name__ == "__main__":
    train_finetune_model()
