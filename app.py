import streamlit as st
import cv2
import numpy as np
from PIL import Image
from ultralytics import YOLO
import tempfile

# Page config
st.set_page_config(page_title="Real-Time Object Detection", page_icon="👁️", layout="wide")

@st.cache_resource
def load_model(model_path):
    # Using caching so the model isn't reloaded every time the user moves a slider
    return YOLO(model_path)

def process_image(image, model, conf_threshold):
    """ Helper to process a single PIL image and return RGB result. """
    img_array = np.array(image)
    if img_array.shape[2] == 4:
        img_array = cv2.cvtColor(img_array, cv2.COLOR_RGBA2RGB)
    
    # Run inference
    results = model.predict(source=img_array, conf=conf_threshold)
    res_plotted = results[0].plot() # YOLO preserves the input color space (RGB)
    
    return res_plotted, results[0]

def main():
    st.title("👁️ AI Object Detection Dashboard")
    st.markdown("Run real-time object detection models locally in your browser.")

    # Sidebar controls
    st.sidebar.header("Model Parameters")
    conf_threshold = st.sidebar.slider("Confidence Threshold", min_value=0.0, max_value=1.0, value=0.25, step=0.05)
    
    # Model Selection
    model_choice = st.sidebar.selectbox("Select Model", ["yolov8n.pt", "finetuned_model/weights/best.pt"])
    
    try:
        if model_choice == "yolov8n.pt":
            model = load_model("yolov8n.pt")
        else:
            model = load_model(f"runs/detect/{model_choice}")
    except Exception as e:
        model = load_model("yolov8n.pt")

    st.sidebar.info("Adjust the threshold to filter out low-confidence detections.")

    # Select input type
    input_source = st.radio("Select Input Source:", ("Image Upload", "Webcam Snapshot", "Video Upload"))

    if input_source == "Image Upload":
        uploaded_file = st.file_uploader("Choose an image...", type=["jpg", "jpeg", "png"])
        if uploaded_file is not None:
            image = Image.open(uploaded_file)
            col1, col2 = st.columns(2)
            with col1:
                st.image(image, caption="Uploaded Original Image", use_container_width=True)
            with st.spinner("Processing image..."):
                res_rgb, results = process_image(image, model, conf_threshold)
            with col2:
                st.image(res_rgb, caption=f"Detected Objects (Conf > {conf_threshold})", use_container_width=True)

    elif input_source == "Webcam Snapshot":
        st.write("Take a picture to instantly scan for objects!")
        camera_image = st.camera_input("Take a picture")
        if camera_image is not None:
            image = Image.open(camera_image)
            with st.spinner("Processing image..."):
                res_rgb, results = process_image(image, model, conf_threshold)
            st.image(res_rgb, caption=f"Detected Objects (Conf > {conf_threshold})", use_container_width=True)

    elif input_source == "Video Upload":
        st.write("Upload a video to parse its frames through the object detection pipeline.")
        uploaded_video = st.file_uploader("Choose a video...", type=["mp4", "avi", "mov"])
        
        if uploaded_video is not None:
            # We must write the video to a tempfile because cv2.VideoCapture requires a file path
            tfile = tempfile.NamedTemporaryFile(delete=False) 
            tfile.write(uploaded_video.read())
            
            # Create a placeholder in the UI for the video frames
            stframe = st.empty()
            cap = cv2.VideoCapture(tfile.name)
            
            if st.button("Start Processing Video"):
                while cap.isOpened():
                    ret, frame = cap.read()
                    if not ret:
                        break
                    
                    # Convert to RGB and run inference
                    frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                    results = model.predict(source=frame_rgb, conf=conf_threshold, verbose=False)
                    
                    # The plotted array is BGR, so we plot it directly telling Streamlit it's BGR
                    res_plotted = results[0].plot()
                    stframe.image(res_plotted, channels="BGR", use_container_width=True)
                
                cap.release()
                st.success("Finished processing video!")

if __name__ == "__main__":
    main()
