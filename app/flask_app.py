"""
flask_app.py
Alternative Flask-based web UI for the AI Image Difference Detection system.

Run with:
    python app/flask_app.py
Then open http://localhost:5000 in your browser.
"""

import json
import os
import uuid

import cv2
import numpy as np
from flask import Flask, render_template, request, send_from_directory, url_for

from diff_engine import run_full_pipeline

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
RESULTS_DIR = os.path.join(BASE_DIR, "static", "results")
os.makedirs(RESULTS_DIR, exist_ok=True)

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 25 * 1024 * 1024  # 25 MB upload limit


@app.route("/", methods=["GET", "POST"])
def index():
    if request.method == "POST":
        file_a = request.files.get("image_a")
        file_b = request.files.get("image_b")
        threshold = float(request.form.get("threshold", 0.15))
        min_area = int(request.form.get("min_area", 40))

        if not file_a or not file_b:
            return render_template("index.html", error="Please upload both images.")

        img_a = cv2.imdecode(np.frombuffer(file_a.read(), np.uint8), cv2.IMREAD_COLOR)
        img_b = cv2.imdecode(np.frombuffer(file_b.read(), np.uint8), cv2.IMREAD_COLOR)

        result = run_full_pipeline(img_a, img_b, threshold=threshold, min_area=min_area)

        session_id = uuid.uuid4().hex[:10]
        session_dir = os.path.join(RESULTS_DIR, session_id)
        os.makedirs(session_dir, exist_ok=True)

        cv2.imwrite(os.path.join(session_dir, "image_a.png"), result["image_a"])
        cv2.imwrite(os.path.join(session_dir, "image_b.png"), result["image_b"])
        cv2.imwrite(os.path.join(session_dir, "mask.png"), result["diff_mask"])
        cv2.imwrite(os.path.join(session_dir, "heatmap.png"), result["heatmap_overlay"])
        cv2.imwrite(os.path.join(session_dir, "annotated.png"), result["annotated_image"])

        with open(os.path.join(session_dir, "report.json"), "w") as f:
            json.dump({"statistics": result["statistics"], "summary": result["summary"]}, f, indent=2)

        img_urls = {
            k: url_for("static", filename=f"results/{session_id}/{fname}")
            for k, fname in [
                ("image_a", "image_a.png"),
                ("image_b", "image_b.png"),
                ("mask", "mask.png"),
                ("heatmap", "heatmap.png"),
                ("annotated", "annotated.png"),
            ]
        }

        return render_template(
            "index.html",
            result=True,
            images=img_urls,
            stats=result["statistics"],
            summary=result["summary"],
        )

    return render_template("index.html")


if __name__ == "__main__":
    app.run(debug=True, host="0.0.0.0", port=5000)
