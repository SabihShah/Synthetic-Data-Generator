import random
import cv2
import numpy as np

CLASS_RULES = {
    "person": {
        "min_size": (80, 160),
        "max_size": (300, 600),
        "can_occulude": True
    },
    "weapon": {
        "min_size": (30, 30),
        "max_size": (120, 120),
        "must_attach_to": "person"
    },
    "vehicle": {
        "min_size": (300, 200),
        "max_size": (700, 500)
    }
}

W, H = 1280, 720
objects = []

def place_object(class_name):
    rules = CLASS_RULES[class_name]

    w = random.randint(*rules["min_size"][0:1])
    h = random.randint(*rules["min_size"][1:2])

    x1 = random.randint(0, W-w)
    y1 = random.randint(H//3, H-h)

    return {
        "class": class_name,
        "bbox": [x1, y1, x1+w, y1+h]
    }

def valid_placement(new_obj, existing):
    for obj in existing:
        obj["z_order"] = int(obj["bbox"][3])
        if iou(new_obj["bbox"], obj["bbox"]) > 0.4:
            return False
    return True

def attach_weapon(person_bbox):
    px1, py1, px2, py2 = person_bbox

    w, h = random.randint(30, 60), random.randint(30, 60)
    x1 = random.randint(px1+20, px2-w-20)
    y1 = random.randint(py1+50, py2-h-50)

    return {
        "class": "weapon",
        "bbox": [x1, y1, x1+w, y1+h]
    }




### Layout Visualization ###

COLOR_MAP = {
    "person": (0, 255, 0),
    "weapon": (255, 0, 0),
    "vehicle": (0, 0, 255)
}

canvas = np.zeros((H, W, 3), dtype=np.uint8)

for obj in objects:
    x1, y1, x2, y2 = obj["bbox"]
    cv2.rectangle(
        canvas,
        (x1, y1),
        (x2, y2),
        COLOR_MAP[obj["class"]],
        -1
    )