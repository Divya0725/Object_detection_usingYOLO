# Real-Time Object Detection - YOLOv8 Demo

**What this is:**  
A resume-ready object detection project scaffold that uses Ultralytics YOLOv8 for inference and a Streamlit demo app.

**What's included**
- `app.py` — Streamlit app for image/video/webcam demo (demo mode).
- `detect.py` — Simple inference script using `ultralytics`.
- `utils/helper.py` — Helper functions for visualization and I/O.
- `requirements.txt` — Python dependencies.
- `main.ipynb` — Notebook template for training / inference steps.
- `data/input_images/sample.jpg` — Small sample image to test the demo.
- `LICENSE` — MIT license.

**How to run (quick)**
1. Create a virtual environment:
   ```bash
   python -m venv venv
   source venv/bin/activate        # macOS / Linux
   venv\Scripts\activate         # Windows
   ```
2. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```
   > Note: `ultralytics` will download model weights (YOLOv8s) the first time you run inference.
3. Run the Streamlit demo:
   ```bash
   streamlit run app.py
   ```
4. Or run a quick detection on the sample image:
   ```bash
   python detect.py --source data/input_images/sample.jpg --save
   ```
   Output will be saved to `data/output/`.

**Notes for your resume / portfolio**
- Add a short demo GIF or video (use a webcam recording) to show real-time detection.
- Mention dataset used if you train a custom model.
- Example resume line:
  > Developed a real-time object detection pipeline using YOLOv8 and Streamlit, enabling image, video, and webcam inference with a modular codebase.
