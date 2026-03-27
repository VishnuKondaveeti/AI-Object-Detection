import cv2
import albumentations as A
import os

def apply_augmentations(image_path, output_dir):
    """
    Demonstrates how to apply advanced augmentations to an image using albumentations.
    This is useful for expanding your dataset before training.
    """
    if not os.path.exists(output_dir):
        os.makedirs(output_dir)

    print(f"Loading image for augmentation: {image_path}")
    image = cv2.imread(image_path)
    if image is None:
        print(f"File not found or unreadable: {image_path}")
        return

    # Convert from BGR (OpenCV default) to RGB (Albumentations default)
    image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

    # Define an augmentation pipeline
    transform = A.Compose([
        A.HorizontalFlip(p=0.5),           # 50% chance to flip horizontally
        A.RandomBrightnessContrast(p=0.5), # 50% chance to adjust brightness/contrast
        A.GaussNoise(p=0.2),               # 20% chance to add Gaussian noise
        # Note: In a real object detection pipeline, you'd also pass `bboxes=...` 
        # so bounding boxes are transformed alongside the image!
    ])

    print("Generating 5 augmented versions...")
    for i in range(5):
        augmented = transform(image=image)
        aug_img = augmented['image']
        
        # Convert back to BGR for saving
        aug_img_bgr = cv2.cvtColor(aug_img, cv2.COLOR_RGB2BGR)
        out_path = os.path.join(output_dir, f"aug_{i}.jpg")
        cv2.imwrite(out_path, aug_img_bgr)
        print(f"Saved: {out_path}")

if __name__ == "__main__":
    # Example usage:
    # apply_augmentations("data/sample.jpg", "data/augmented/")
    print("Run this script with a valid image path to test the augmentation pipeline.")
