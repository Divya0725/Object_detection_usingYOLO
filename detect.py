"""
Simple detection script using ultralytics YOLOv8.
Usage:
    python detect.py --source data/input_images/sample.jpg --save
"""
import argparse
from ultralytics import YOLO
from pathlib import Path
from utils.helper import ensure_dir
from PIL import Image

def run(source="data/input_images/sample.jpg", save=False, model_name="yolov8s"):
    model = YOLO(model_name)  # will download weights if needed
    results = model(source)
    outdir = Path("data/output")
    ensure_dir(outdir)
    # save annotated image(s)
    for i, r in enumerate(results):
        # r.boxes.data -> xyxy, confidence, cls
        annotated = r.plot()
        out_path = outdir / f"det_{i}.jpg"
        Image.fromarray(annotated).save(out_path)
        print("Saved:", out_path)

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", type=str, default="data/input_images/sample.jpg")
    parser.add_argument("--save", action="store_true")
    parser.add_argument("--model", type=str, default="yolov8s")
    args = parser.parse_args()
    run(source=args.source, save=args.save, model_name=args.model)
