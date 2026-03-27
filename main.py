import cv2
import argparse
from src.detector import RealTimeDetector

def main():
    parser = argparse.ArgumentParser(description="Real-Time Object Detection")
    parser.add_argument("--source", default="0", help="Video source (0 for webcam, or path to video file)")
    parser.add_argument("--model", default="yolov8n.pt", help="Path to YOLO model (.pt or .onnx)")
    args = parser.parse_args()

    # Initialize the detector
    detector = RealTimeDetector(model_path=args.model)

    # Initialize video capture
    # If source is a digit, treat it as a camera index
    source = int(args.source) if args.source.isdigit() else args.source
    cap = cv2.VideoCapture(source)

    if not cap.isOpened():
        print(f"Error: Could not open video source '{args.source}'")
        return

    print("Starting video stream. Press 'q' to quit.")
    
    while True:
        ret, frame = cap.read()
        if not ret:
            print("End of video stream or cannot read frame.")
            break

        # Process the frame (Resize if needed for extremely high res, but YOLO handles varied inputs)
        # frame = cv2.resize(frame, (1280, 720))
        processed_frame = detector.process_frame(frame)

        # Display the output
        cv2.imshow("Real-Time Object Detection", processed_frame)

        # Break the loop if 'q' is pressed
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    # Clean up
    cap.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    main()
