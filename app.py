"""
Streamlit demo for YOLOv8 inference.
Run: streamlit run app.py
"""
import streamlit as st
from ultralytics import YOLO
from PIL import Image
import cv2
import tempfile
from utils.helper import ensure_dir
import numpy as np
from pathlib import Path

st.set_page_config(page_title="YOLOv8 Demo", layout="wide")
st.title("YOLOv8 - Object Detection Demo")

model_name = st.sidebar.selectbox("Model", ["yolov8s", "yolov8n", "yolov8m"])
task = st.sidebar.radio("Input", ["Image", "Video", "Webcam"])
confidence = st.sidebar.slider("Confidence threshold", 0.0, 1.0, 0.25)

model = None
@st.cache_resource
def load_model(name):
    return YOLO(name)

if st.button("Load model"):
    with st.spinner("Loading model..."):
        model = load_model(model_name)
    st.success("Model loaded. Try inference!")

if task == "Image":
    uploaded = st.file_uploader("Upload an image", type=["jpg","jpeg","png"])
    if uploaded is not None:
        img = Image.open(uploaded).convert("RGB")
        st.image(img, caption="Input", use_column_width=True)
        if st.button("Run detection on image"):
            m = load_model(model_name)
            results = m(np.array(img))
            annotated = results[0].plot()
            st.image(annotated, caption="Detections", use_column_width=True)
elif task == "Video":
    uploaded = st.file_uploader("Upload a video", type=["mp4","mov","avi"])
    if uploaded is not None:
        tfile = tempfile.NamedTemporaryFile(delete=False)
        tfile.write(uploaded.read())
        if st.button("Run detection on video"):
            m = load_model(model_name)
            # ultralytics can process video paths directly
            results = m(tfile.name, save=False, conf=confidence)
            st.info("Processing complete. Check data/output for frames.")
elif task == "Webcam":
    st.info("Webcam demo: run locally. Click to open webcam.")
    if st.button("Run webcam -> press ESC to stop (local only)"):
        m = load_model(model_name)
        cap = cv2.VideoCapture(0)
        outdir = Path("data/output")
        ensure_dir(outdir)
        i = 0
        while True:
            ret, frame = cap.read()
            if not ret:
                break
            res = m(frame)[0]
            ann = res.plot()
            cv2.imshow("YOLOv8 Webcam", ann[:,:,::-1])
            if cv2.waitKey(1) & 0xFF == 27:
                break
            i += 1
        cap.release()
        cv2.destroyAllWindows()
        st.success("Webcam session ended.")
