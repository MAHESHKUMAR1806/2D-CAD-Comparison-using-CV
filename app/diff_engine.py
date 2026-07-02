"""
diff_engine.py
Core AI/CV engine for:
 - Image preprocessing (resize, align, denoise)
 - Difference detection using SSIM (scikit-image) + OpenCV
 - Difference mask, heatmap, bounding box generation
 - Statistics calculation
 - Human-readable change summary generation

Author: Generated for "AI-Based Image Difference Detection" project
"""

import cv2
import numpy as np
from skimage.metrics import structural_similarity as ssim


# --------------------------------------------------------------------------
# 1. PREPROCESSING
# --------------------------------------------------------------------------

def load_image(path_or_bytes):
    """Load an image from a file path or raw bytes into a BGR numpy array."""
    if isinstance(path_or_bytes, (bytes, bytearray)):
        arr = np.frombuffer(path_or_bytes, dtype=np.uint8)
        img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    else:
        img = cv2.imread(str(path_or_bytes), cv2.IMREAD_COLOR)
    if img is None:
        raise ValueError("Could not load image. Please check the file format.")
    return img


def resize_to_match(img_a, img_b):
    """Resize image B to match image A's dimensions (keeps A as reference size)."""
    h, w = img_a.shape[:2]
    img_b_resized = cv2.resize(img_b, (w, h), interpolation=cv2.INTER_AREA)
    return img_a, img_b_resized


def denoise(img, strength=5):
    """Light denoising to reduce false positives from sensor/compression noise."""
    return cv2.fastNlMeansDenoisingColored(img, None, strength, strength, 7, 21)


def align_images(img_a, img_b, max_features=2000, good_match_percent=0.15):
    """
    Align image B onto image A using ORB feature matching + homography.
    Falls back to the original image B if not enough matches are found
    (e.g. very different or textureless images).
    """
    gray_a = cv2.cvtColor(img_a, cv2.COLOR_BGR2GRAY)
    gray_b = cv2.cvtColor(img_b, cv2.COLOR_BGR2GRAY)

    orb = cv2.ORB_create(max_features)
    kp_a, des_a = orb.detectAndCompute(gray_a, None)
    kp_b, des_b = orb.detectAndCompute(gray_b, None)

    if des_a is None or des_b is None or len(kp_a) < 4 or len(kp_b) < 4:
        return img_b, False

    matcher = cv2.DescriptorMatcher_create(cv2.DESCRIPTOR_MATCHER_BRUTEFORCE_HAMMING)
    matches = matcher.match(des_a, des_b, None)
    matches = sorted(matches, key=lambda x: x.distance)

    num_good = max(4, int(len(matches) * good_match_percent))
    matches = matches[:num_good]

    if len(matches) < 4:
        return img_b, False

    points_a = np.zeros((len(matches), 2), dtype=np.float32)
    points_b = np.zeros((len(matches), 2), dtype=np.float32)
    for i, m in enumerate(matches):
        points_a[i, :] = kp_a[m.queryIdx].pt
        points_b[i, :] = kp_b[m.trainIdx].pt

    h_matrix, mask = cv2.findHomography(points_b, points_a, cv2.RANSAC)
    if h_matrix is None:
        return img_b, False

    height, width = img_a.shape[:2]
    aligned = cv2.warpPerspective(img_b, h_matrix, (width, height))
    return aligned, True


def preprocess(img_a, img_b, do_denoise=True, do_align=True):
    """Full preprocessing pipeline: resize -> (optional) align -> (optional) denoise."""
    img_a, img_b = resize_to_match(img_a, img_b)

    aligned = False
    if do_align:
        img_b, aligned = align_images(img_a, img_b)

    if do_denoise:
        img_a_p = denoise(img_a)
        img_b_p = denoise(img_b)
    else:
        img_a_p, img_b_p = img_a, img_b

    return img_a, img_b, img_a_p, img_b_p, aligned


# --------------------------------------------------------------------------
# 2. DIFFERENCE DETECTION (SSIM + OpenCV)
# --------------------------------------------------------------------------

def compute_ssim_diff(img_a, img_b):
    """
    Compute SSIM between two images (grayscale) and return:
     - similarity score (0-1, 1 = identical)
     - diff map (float, 0-1, inverted so higher = more different)
    """
    gray_a = cv2.cvtColor(img_a, cv2.COLOR_BGR2GRAY)
    gray_b = cv2.cvtColor(img_b, cv2.COLOR_BGR2GRAY)

    score, diff = ssim(gray_a, gray_b, full=True)
    diff_inverted = 1.0 - diff  # higher value = more different
    diff_inverted = np.clip(diff_inverted, 0, 1)
    return score, diff_inverted


def build_mask(diff_map, threshold=0.15, kernel_size=5):
    """
    Threshold the SSIM diff map into a binary mask and clean it up
    with morphological operations to remove noise / fill small gaps.
    """
    mask = (diff_map > threshold).astype(np.uint8) * 255

    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (kernel_size, kernel_size))
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
    mask = cv2.dilate(mask, kernel, iterations=1)
    return mask


def build_heatmap(diff_map, base_image, alpha=0.55):
    """Overlay a color heatmap (JET colormap) of the diff_map onto the base image."""
    diff_uint8 = (diff_map * 255).astype(np.uint8)
    diff_blurred = cv2.GaussianBlur(diff_uint8, (11, 11), 0)
    heatmap_color = cv2.applyColorMap(diff_blurred, cv2.COLORMAP_JET)
    overlay = cv2.addWeighted(heatmap_color, alpha, base_image, 1 - alpha, 0)
    return heatmap_color, overlay


def find_bounding_boxes(mask, min_area=40):
    """Find contours in the mask and return filtered bounding boxes (x, y, w, h)."""
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    boxes = []
    for c in contours:
        area = cv2.contourArea(c)
        if area >= min_area:
            x, y, w, h = cv2.boundingRect(c)
            boxes.append((x, y, w, h, area))
    # Sort largest first
    boxes.sort(key=lambda b: b[4], reverse=True)
    return boxes


def draw_bounding_boxes(image, boxes, color=(0, 0, 255), thickness=2):
    """Draw bounding boxes with numbered labels on a copy of the image."""
    annotated = image.copy()
    for idx, (x, y, w, h, area) in enumerate(boxes, start=1):
        cv2.rectangle(annotated, (x, y), (x + w, y + h), color, thickness)
        label = f"#{idx}"
        cv2.putText(annotated, label, (x, max(0, y - 8)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2, cv2.LINE_AA)
    return annotated


# --------------------------------------------------------------------------
# 3. STATISTICS
# --------------------------------------------------------------------------

def compute_statistics(mask, boxes, ssim_score, image_shape):
    """Compute summary statistics about the detected differences."""
    total_pixels = image_shape[0] * image_shape[1]
    changed_pixels = int(np.count_nonzero(mask))
    percent_changed = round((changed_pixels / total_pixels) * 100, 3) if total_pixels else 0.0

    region_stats = []
    for idx, (x, y, w, h, area) in enumerate(boxes, start=1):
        region_stats.append({
            "region_id": idx,
            "x": int(x), "y": int(y), "width": int(w), "height": int(h),
            "area_px": int(area),
            "percent_of_image": round((area / total_pixels) * 100, 3) if total_pixels else 0.0
        })

    stats = {
        "similarity_score": round(float(ssim_score), 4),
        "difference_score": round(1.0 - float(ssim_score), 4),
        "num_changed_regions": len(boxes),
        "total_changed_area_px": changed_pixels,
        "percent_image_changed": percent_changed,
        "image_width": int(image_shape[1]),
        "image_height": int(image_shape[0]),
        "regions": region_stats,
    }
    return stats


# --------------------------------------------------------------------------
# 4. SUMMARY GENERATION (rule-based, with optional LLM hook)
# --------------------------------------------------------------------------

def classify_change_magnitude(percent_changed):
    if percent_changed < 0.5:
        return "negligible"
    elif percent_changed < 2:
        return "minor"
    elif percent_changed < 10:
        return "moderate"
    elif percent_changed < 30:
        return "significant"
    else:
        return "extensive"


def region_location_description(x, y, w, h, img_w, img_h):
    """Roughly describe where a region is located (e.g. 'top-left', 'center')."""
    cx, cy = x + w / 2, y + h / 2
    col = "left" if cx < img_w / 3 else ("center" if cx < 2 * img_w / 3 else "right")
    row = "top" if cy < img_h / 3 else ("middle" if cy < 2 * img_h / 3 else "bottom")
    if row == "middle" and col == "center":
        return "center"
    return f"{row}-{col}"


def generate_rule_based_summary(stats):
    """Generate a human-readable summary purely from computed statistics (no external API needed)."""
    magnitude = classify_change_magnitude(stats["percent_image_changed"])
    n_regions = stats["num_changed_regions"]
    img_w, img_h = stats["image_width"], stats["image_height"]

    lines = []
    lines.append(
        f"Overall, the two images are {stats['similarity_score'] * 100:.2f}% structurally similar, "
        f"indicating a {magnitude} level of change."
    )

    if n_regions == 0:
        lines.append("No significant changed regions were detected between the two images.")
    else:
        lines.append(
            f"A total of {n_regions} changed region(s) were detected, covering approximately "
            f"{stats['percent_image_changed']}% of the image area."
        )
        top_regions = stats["regions"][:5]
        for r in top_regions:
            loc = region_location_description(r["x"], r["y"], r["width"], r["height"], img_w, img_h)
            lines.append(
                f"  - Region #{r['region_id']}: located in the {loc} area of the image, "
                f"size {r['width']}x{r['height']} px, covering {r['percent_of_image']}% of the total image."
            )
        if n_regions > 5:
            lines.append(f"  ...and {n_regions - 5} additional smaller region(s).")

    if magnitude in ("significant", "extensive"):
        lines.append("Recommendation: Review flagged regions closely as substantial modifications were found.")
    elif magnitude == "moderate":
        lines.append("Recommendation: Moderate changes detected; a visual review is advised.")
    else:
        lines.append("Recommendation: Changes are minimal; likely within acceptable tolerance.")

    return "\n".join(lines)


def generate_ai_summary(stats, api_key=None, provider="none"):
    """
    Optional hook for an LLM-generated summary (OpenAI or Gemini).
    Falls back to the rule-based summary if no API key / provider is configured,
    or if the API call fails for any reason.
    """
    if provider == "none" or not api_key:
        return generate_rule_based_summary(stats)

    prompt = (
        "You are an assistant that writes a short, clear, professional summary of image comparison "
        "results for a technical report. Here are the computed statistics in JSON:\n"
        f"{stats}\n\n"
        "Write a concise 3-6 sentence summary describing the extent and nature of the changes, "
        "and end with one actionable recommendation."
    )

    try:
        if provider == "openai":
            from openai import OpenAI
            client = OpenAI(api_key=api_key)
            resp = client.chat.completions.create(
                model="gpt-4o-mini",
                messages=[{"role": "user", "content": prompt}],
                max_tokens=300,
            )
            return resp.choices[0].message.content.strip()

        elif provider == "gemini":
            import google.generativeai as genai
            genai.configure(api_key=api_key)
            model = genai.GenerativeModel("gemini-1.5-flash")
            resp = model.generate_content(prompt)
            return resp.text.strip()

    except Exception as e:
        return generate_rule_based_summary(stats) + f"\n\n[Note: AI summary API call failed ({e}); showing rule-based summary instead.]"

    return generate_rule_based_summary(stats)


# --------------------------------------------------------------------------
# 5. FULL PIPELINE
# --------------------------------------------------------------------------

def run_full_pipeline(img_a, img_b, threshold=0.15, min_area=40,
                       do_denoise=True, do_align=True,
                       ai_provider="none", ai_api_key=None):
    """
    Run the complete detection pipeline and return a dict with every
    intermediate/output artifact needed by the UI or API layer.
    """
    orig_a, orig_b, proc_a, proc_b, aligned = preprocess(
        img_a, img_b, do_denoise=do_denoise, do_align=do_align
    )

    ssim_score, diff_map = compute_ssim_diff(proc_a, proc_b)
    mask = build_mask(diff_map, threshold=threshold)
    heatmap_color, heatmap_overlay = build_heatmap(diff_map, orig_a)
    boxes = find_bounding_boxes(mask, min_area=min_area)
    annotated = draw_bounding_boxes(orig_b, boxes)

    stats = compute_statistics(mask, boxes, ssim_score, orig_a.shape)
    summary = generate_ai_summary(stats, api_key=ai_api_key, provider=ai_provider)

    return {
        "image_a": orig_a,
        "image_b": orig_b,
        "diff_mask": mask,
        "heatmap_color": heatmap_color,
        "heatmap_overlay": heatmap_overlay,
        "annotated_image": annotated,
        "boxes": boxes,
        "statistics": stats,
        "summary": summary,
        "was_aligned": aligned,
    }
