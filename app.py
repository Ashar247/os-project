import streamlit as st
import cv2
import numpy as np
from PIL import Image
from ultralytics import YOLO
import tempfile
import time

ST_TITLE = "Precision Crop & Weed Detection"
MODEL_PATH = "model/best.pt"

st.set_page_config(page_title="Crop & Weed Detection", layout="wide")

st.markdown("""
    <style>
    .main {
        background-color: #f0f2f6;
    }
    .stAlert {
        border-radius: 10px;
    }
    .css-1offfwp {
        background-color: #ffffff;
        border-radius: 15px;
        padding: 20px;
        box-shadow: 0 4px 6px rgba(0,0,0,0.1);
    }
    h1 {
        color: #1e7e34;
        font-family: 'Inter', sans-serif;
    }
    .status-box {
        padding: 10px;
        border-radius: 5px;
        margin-bottom: 10px;
        font-weight: bold;
        text-align: center;
    }
    .spraying { background-color: #ff4b4b; color: white; }
    .idle { background-color: #28a745; color: white; }
    </style>
    """, unsafe_allow_html=True)

if 'spraying' not in st.session_state:
    st.session_state.spraying = False
if 'last_spray_time' not in st.session_state:
    st.session_state.last_spray_time = 0

@st.cache_resource
def load_model():
    try:
        return YOLO(MODEL_PATH)
    except Exception as e:
        st.error(f"Error loading model: {e}")
        return None

def plot_bboxes(frame, results, conf_threshold):
    weed_detected = False
    for r in results:
        for box in r.boxes:
            conf = float(box.conf[0])
            if conf < conf_threshold:
                continue
                
            cls = int(box.cls[0])
            x1, y1, x2, y2 = map(int, box.xyxy[0])
            name = model.names[cls]
            
            if name.lower() == "weed":
                weed_detected = True
                color = (0, 0, 255) # Red for weed
                label = f"WEED {conf:.2f}"
            else:
                color = (0, 255, 0) # Green for crop
                label = f"{name} {conf:.2f}"
            
            cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
            cv2.putText(frame, label, (x1, y1 - 10),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)
    
    return frame, weed_detected

st.title(ST_TITLE)
model = load_model()
if model:
    st.sidebar.title("Settings")
    input_type = st.sidebar.selectbox("Choose Input Source", ["Image", "Video", "Webcam Feed"])
    conf_threshold = st.sidebar.slider("Confidence Threshold", 0.0, 1.0, 0.4)
    
    col1, col2 = st.columns([2, 1])

    if input_type == "Image":
        with col1:
            uploaded_file = st.file_uploader("Upload an Image", type=['jpg', 'jpeg', 'png'])
            if uploaded_file is not None:
                image = Image.open(uploaded_file)
                frame = np.array(image)
                frame = cv2.cvtColor(frame, cv2.COLOR_RGB2BGR)
                
                results = model(frame, verbose=False)
                annotated_frame, weed_found = plot_bboxes(frame.copy(), results, conf_threshold)
                
                st.image(cv2.cvtColor(annotated_frame, cv2.COLOR_BGR2RGB), use_container_width=True)
                
                with col2:
                    st.subheader("Detection Summary")
                    if weed_found:
                        st.error("Weed Detected!")
                    else:
                        st.success("Area Clear")
                    
                    st.json(model.names)

    elif input_type == "Video":
        with col1:
            uploaded_video = st.file_uploader("Upload a Video", type=['mp4', 'avi', 'mov'])
            if uploaded_video is not None:
                tfile = tempfile.NamedTemporaryFile(delete=False)
                tfile.write(uploaded_video.read())
                
                cap = cv2.VideoCapture(tfile.name)
                st_frame = st.empty()
                
                stop_btn = st.button("Stop Processing")
                
                while cap.isOpened() and not stop_btn:
                    ret, frame = cap.read()
                    if not ret:
                        break
                    
                    results = model(frame, verbose=False)
                    annotated_frame, weed_found = plot_bboxes(frame, results, conf_threshold)
                    
                    st_frame.image(cv2.cvtColor(annotated_frame, cv2.COLOR_BGR2RGB), channels="RGB", use_container_width=True)
                    
                    if weed_found:
                        with col2:
                            st.error("🚿 SPRAYING ACTIVE")
                    
                cap.release()

    elif input_type == "Webcam Feed":
        with col1:
            st.info("Using Local Webcam Feed")
            run = st.checkbox("Start Webcam")
            st_frame = st.empty()
            
            if run:
                cap = cv2.VideoCapture(0)
                while cap.isOpened() and run:
                    ret, frame = cap.read()
                    if not ret:
                        st.error("Failed to access webcam.")
                        break
                    
                    results = model(frame, verbose=False)
                    annotated_frame, weed_found = plot_bboxes(frame, results, conf_threshold)
                    st_frame.image(cv2.cvtColor(annotated_frame, cv2.COLOR_BGR2RGB), channels="RGB", use_container_width=True)
                    if weed_found:
                        st.sidebar.warning("🚿 SPRAYING...")
                cap.release()
            else:
                st.write("Webcam is stopped.")
else:
    st.error("Model could not be loaded. Please check the path.")
