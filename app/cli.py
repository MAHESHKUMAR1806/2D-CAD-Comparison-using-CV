"""
cli.py
Command-line interface to run the image difference detection pipeline
without a UI. Useful for batch processing or scripting.

Usage:
    python cli.py --image_a path/to/A.png --image_b path/to/B.png --out_dir outputs/
"""

import argparse
import json
import os

import cv2

from diff_engine import run_full_pipeline


def main():
    parser = argparse.ArgumentParser(description="AI-Based Image Difference Detection (CLI)")
    parser.add_argument("--image_a", required=True, help="Path to the reference image")
    parser.add_argument("--image_b", required=True, help="Path to the comparison image")
    parser.add_argument("--out_dir", default="outputs", help="Directory to save results")
    parser.add_argument("--threshold", type=float, default=0.15, help="Difference sensitivity threshold")
    parser.add_argument("--min_area", type=int, default=40, help="Minimum region area in pixels")
    parser.add_argument("--no_align", action="store_true", help="Disable auto image alignment")
    parser.add_argument("--no_denoise", action="store_true", help="Disable denoising")
    parser.add_argument("--ai_provider", choices=["none", "openai", "gemini"], default="none")
    parser.add_argument("--ai_api_key", default=None)
    args = parser.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)

    img_a = cv2.imread(args.image_a, cv2.IMREAD_COLOR)
    img_b = cv2.imread(args.image_b, cv2.IMREAD_COLOR)
    if img_a is None or img_b is None:
        raise SystemExit("Error: could not read one or both input images.")

    result = run_full_pipeline(
        img_a, img_b,
        threshold=args.threshold,
        min_area=args.min_area,
        do_denoise=not args.no_denoise,
        do_align=not args.no_align,
        ai_provider=args.ai_provider,
        ai_api_key=args.ai_api_key,
    )

    cv2.imwrite(os.path.join(args.out_dir, "diff_mask.png"), result["diff_mask"])
    cv2.imwrite(os.path.join(args.out_dir, "heatmap_overlay.png"), result["heatmap_overlay"])
    cv2.imwrite(os.path.join(args.out_dir, "heatmap_raw.png"), result["heatmap_color"])
    cv2.imwrite(os.path.join(args.out_dir, "annotated.png"), result["annotated_image"])

    report = {"statistics": result["statistics"], "summary": result["summary"]}
    with open(os.path.join(args.out_dir, "report.json"), "w") as f:
        json.dump(report, f, indent=2)

    print("\n=== Difference Statistics ===")
    print(json.dumps(result["statistics"], indent=2))
    print("\n=== Summary ===")
    print(result["summary"])
    print(f"\nAll outputs saved to: {os.path.abspath(args.out_dir)}")


if __name__ == "__main__":
    main()
