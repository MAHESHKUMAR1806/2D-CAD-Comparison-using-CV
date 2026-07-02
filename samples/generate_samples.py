"""
generate_samples.py
Generates two synthetic sample images (A: reference, B: modified) so you can
test the pipeline immediately without needing your own images.

Usage:
    python samples/generate_samples.py
"""

import cv2
import numpy as np
import os

OUT_DIR = os.path.dirname(os.path.abspath(__file__))


def make_reference():
    img = np.full((500, 700, 3), 245, dtype=np.uint8)
    cv2.rectangle(img, (50, 50), (250, 200), (200, 150, 100), -1)
    cv2.circle(img, (450, 130), 80, (100, 200, 100), -1)
    cv2.putText(img, "REFERENCE DRAWING", (150, 300), cv2.FONT_HERSHEY_SIMPLEX, 1, (50, 50, 50), 2)
    cv2.line(img, (50, 350), (650, 350), (0, 0, 0), 2)
    cv2.rectangle(img, (400, 380), (600, 460), (150, 100, 200), -1)
    return img


def make_comparison(ref):
    img = ref.copy()
    # Change 1: move/resize the rectangle color
    cv2.rectangle(img, (50, 50), (250, 200), (245, 245, 245), -1)
    cv2.rectangle(img, (80, 60), (280, 210), (0, 0, 255), -1)
    # Change 2: remove the circle (paint over)
    cv2.circle(img, (450, 130), 80, (245, 245, 245), -1)
    # Change 3: add a new shape
    cv2.rectangle(img, (500, 380), (650, 470), (255, 0, 0), -1)
    return img


if __name__ == "__main__":
    ref = make_reference()
    comp = make_comparison(ref)
    cv2.imwrite(os.path.join(OUT_DIR, "sample_A_reference.png"), ref)
    cv2.imwrite(os.path.join(OUT_DIR, "sample_B_comparison.png"), comp)
    print("Sample images created in:", OUT_DIR)
