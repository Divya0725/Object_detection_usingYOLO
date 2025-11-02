import cv2
import numpy as np
from pathlib import Path
from PIL import Image

def draw_boxes_pil(image_pil, boxes, labels=None, scores=None):
    """
    Draw boxes on PIL image. boxes: list of [x1,y1,x2,y2]
    """
    import PIL.ImageDraw as ImageDraw
    draw = ImageDraw.Draw(image_pil)
    for i, b in enumerate(boxes):
        x1,y1,x2,y2 = b
        draw.rectangle([x1,y1,x2,y2], outline="red", width=3)
        txt = ""
        if labels is not None and i < len(labels):
            txt += str(labels[i])
        if scores is not None and i < len(scores):
            txt += f" {scores[i]:.2f}"
        if txt:
            draw.text((x1, max(0,y1-12)), txt, fill="red")
    return image_pil

def ensure_dir(path):
    p = Path(path)
    p.mkdir(parents=True, exist_ok=True)
    return p
