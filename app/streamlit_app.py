"""
streamlit_app.py
Streamlit UI for the AI-Based Image Difference Detection, Heatmap Visualization,
and Automated Change Summarization system.

Run with:
    streamlit run app/streamlit_app.py
"""

import io
import json
import cv2
import numpy as np
import streamlit as st
from PIL import Image

from diff_engine import run_full_pipeline


st.set_page_config(
    page_title="AI Image Difference Detector",
    page_icon="🔍",
    layout="wide",
)


def cv2_to_pil(img_bgr):
    """Convert an OpenCV BGR image to a PIL RGB image for display/download."""
    img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
    return Image.fromarray(img_rgb)


def pil_download_button(label, img_bgr, filename, key):
    pil_img = cv2_to_pil(img_bgr)
    buf = io.BytesIO()
    pil_img.save(buf, format="PNG")
    st.download_button(label, data=buf.getvalue(), file_name=filename,
                        mime="image/png", key=key, use_container_width=True)


def main():
    st.title("🔍 AI-Based Image Difference Detection")
    st.caption(
        "Upload a Reference image and a Comparison image to detect differences, "
        "visualize them as a heatmap, and get an automatic change summary."
    )

    # ---------------- Sidebar settings ----------------
    with st.sidebar:
        st.header("⚙️ Settings")
        threshold = st.slider("Difference sensitivity threshold", 0.01, 0.9, 0.15, 0.01,
                               help="Lower = more sensitive (detects smaller changes).")
        min_area = st.slider("Minimum region size (pixels²)", 10, 5000, 40, 10,
                              help="Filters out tiny noise regions.")
        do_align = st.checkbox("Auto-align images (feature-based)", value=True)
        do_denoise = st.checkbox("Apply denoising", value=True)

        st.divider()
        st.subheader("AI Summary (optional)")
        ai_provider = st.selectbox("Summary provider", ["Rule-based (offline)", "OpenAI", "Gemini"])
        ai_api_key = None
        provider_map = {"Rule-based (offline)": "none", "OpenAI": "openai", "Gemini": "gemini"}
        provider = provider_map[ai_provider]
        if provider != "none":
            ai_api_key = st.text_input(f"{ai_provider} API Key", type="password")
            st.caption("Key is used only for this session and never stored.")

    # ---------------- Uploads ----------------
    col1, col2 = st.columns(2)
    with col1:
        file_a = st.file_uploader("📁 Upload Reference Image (A)", type=["png", "jpg", "jpeg", "bmp", "tiff"])
    with col2:
        file_b = st.file_uploader("📁 Upload Comparison Image (B)", type=["png", "jpg", "jpeg", "bmp", "tiff"])

    if file_a and file_b:
        img_a_bytes = file_a.read()
        img_b_bytes = file_b.read()

        img_a = cv2.imdecode(np.frombuffer(img_a_bytes, np.uint8), cv2.IMREAD_COLOR)
        img_b = cv2.imdecode(np.frombuffer(img_b_bytes, np.uint8), cv2.IMREAD_COLOR)

        st.subheader("Original Images")
        c1, c2 = st.columns(2)
        c1.image(cv2_to_pil(img_a), caption="Reference Image (A)", use_container_width=True)
        c2.image(cv2_to_pil(img_b), caption="Comparison Image (B)", use_container_width=True)

        run_btn = st.button("🚀 Run Difference Detection", type="primary", use_container_width=True)

        if run_btn:
            with st.spinner("Analyzing images... this may take a few seconds."):
                result = run_full_pipeline(
                    img_a, img_b,
                    threshold=threshold,
                    min_area=min_area,
                    do_denoise=do_denoise,
                    do_align=do_align,
                    ai_provider=provider,
                    ai_api_key=ai_api_key,
                )

            st.success("Analysis complete!")
            if result["was_aligned"]:
                st.info("Image B was automatically aligned to Image A using feature matching.")

            st.divider()
            st.subheader("📊 Difference Statistics")
            stats = result["statistics"]
            m1, m2, m3, m4 = st.columns(4)
            m1.metric("Similarity Score", f"{stats['similarity_score'] * 100:.2f}%")
            m2.metric("Changed Regions", stats["num_changed_regions"])
            m3.metric("% Image Changed", f"{stats['percent_image_changed']}%")
            m4.metric("Changed Area (px)", f"{stats['total_changed_area_px']:,}")

            st.divider()
            st.subheader("🖼️ Visual Outputs")
            v1, v2 = st.columns(2)
            with v1:
                st.image(cv2_to_pil(result["diff_mask"]), caption="Difference Mask", use_container_width=True)
                pil_download_button("⬇️ Download Mask", result["diff_mask"], "diff_mask.png", "dl_mask")
            with v2:
                st.image(cv2_to_pil(result["heatmap_overlay"]), caption="Heatmap Overlay", use_container_width=True)
                pil_download_button("⬇️ Download Heatmap", result["heatmap_overlay"], "heatmap.png", "dl_heat")

            v3, v4 = st.columns(2)
            with v3:
                st.image(cv2_to_pil(result["heatmap_color"]), caption="Raw Heatmap", use_container_width=True)
                pil_download_button("⬇️ Download Raw Heatmap", result["heatmap_color"], "heatmap_raw.png", "dl_heat_raw")
            with v4:
                st.image(cv2_to_pil(result["annotated_image"]), caption="Annotated Image (Bounding Boxes)", use_container_width=True)
                pil_download_button("⬇️ Download Annotated Image", result["annotated_image"], "annotated.png", "dl_annot")

            st.divider()
            st.subheader("📝 AI-Generated Change Summary")
            st.text_area("Summary", result["summary"], height=220)

            st.divider()
            st.subheader("📋 Detailed Region Statistics")
            if stats["regions"]:
                st.dataframe(stats["regions"], use_container_width=True)
            else:
                st.write("No individual regions detected above the size threshold.")

            st.download_button(
                "⬇️ Download Full Report (JSON)",
                data=json.dumps({"statistics": stats, "summary": result["summary"]}, indent=2),
                file_name="difference_report.json",
                mime="application/json",
                use_container_width=True,
            )
    else:
        st.info("👆 Upload both images to begin.")


if __name__ == "__main__":
    main()
