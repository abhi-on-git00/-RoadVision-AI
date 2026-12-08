
import io
import hashlib
import threading
import time
import numpy as np
from PIL import ImageDraw, ImageFont
import cv2
from pathlib import Path
import streamlit as st
import pandas as pd
from PIL import Image, ImageOps
from ultralytics import YOLO

# Page configuration
st.set_page_config(
    page_title="RoadVision AI",
    page_icon="🛣️",
    layout="wide"
)

# Dashboard styling
st.markdown("""
<style>
.stApp {
    background: #101419;
    color: #e8edf3;
}

[data-testid="stHeader"] {
    background: transparent;
}

[data-testid="stSidebar"] {
    background: #1c222b;
}

.block-container {
    max-width: 1400px;
    padding-top: 3rem;
}

h1, h2, h3 {
    color: #f1f5f9 !important;
}

.hero {
    position: relative;
    overflow: hidden;
    background: linear-gradient(110deg, #151b22 25%, #353126);
    border: 1px solid #655332;
    border-radius: 22px;
    padding: 48px 32px;
    margin-bottom: 20px;
    animation: appear 0.6s ease;
}

.hero h1 {
    font-size: clamp(32px, 5vw, 64px);
    line-height: 1.05;
    margin: 14px 0;
}

.hero p {
    color: #c8d0da;
    max-width: 550px;
}

.eyebrow {
    color: #f5b942;
    letter-spacing: 2px;
    font-size: 12px;
    font-weight: 700;
}

.road {
    position: absolute;
    right: 0;
    bottom: 0;
    width: 40%;
    height: 100%;
    opacity: 0.25;
    pointer-events: none;
}

.features {
    display: grid;
    grid-template-columns: repeat(3, 1fr);
    gap: 12px;
    margin-bottom: 24px;
}

.feature {
    background: #1c222b;
    border: 1px solid #343b44;
    border-radius: 14px;
    padding: 20px;
    transition: transform 0.2s, border-color 0.2s;
}

.feature:hover {
    transform: translateY(-4px);
    border-color: #f5b942;
}

.feature b {
    color: #f5b942;
    display: block;
    margin-bottom: 8px;
}

.feature span {
    color: #c8d0da;
    font-size: 14px;
}

[data-testid="stMetric"] {
    background: #1c222b;
    border: 1px solid #343b44;
    border-radius: 14px;
    padding: 18px;
}

[data-testid="stMetricValue"] {
    color: #f5b942 !important;
}

/* Improved button visibility */
.stApp .stButton button,
.stApp .stDownloadButton button,
.stApp [data-testid="stFileUploader"] button {
    background: #f5b942 !important;
    color: #101419 !important;
    border: 1px solid #f5b942 !important;
    border-radius: 10px !important;
    font-weight: 700 !important;
}

.stApp .stButton button p,
.stApp .stDownloadButton button p,
.stApp [data-testid="stFileUploader"] button p {
    color: #101419 !important;
}

.stApp .stButton button:hover,
.stApp .stDownloadButton button:hover {
    background: #ffd477 !important;
    color: #101419 !important;
}

.stApp button:focus-visible {
    outline: 3px solid #f5b942;
    outline-offset: 3px;
}

/* Improved text readability */
[data-testid="stWidgetLabel"] p,
[data-testid="stCaptionContainer"] p,
[data-testid="stMetricLabel"] p,
[data-testid="stRadio"] label p {
    color: #e8edf3 !important;
}

[data-testid="stFileUploaderDropzone"] {
    background: #1c222b;
    border: 1px dashed #77623e;
}

@keyframes appear {
    from {
        opacity: 0;
        transform: translateY(8px);
    }
    to {
        opacity: 1;
        transform: translateY(0);
    }
}

@media(max-width: 650px) {
    .features {
        grid-template-columns: 1fr;
    }

    .hero {
        padding: 26px;
    }

    .road {
        opacity: 0.12;
    }
}

@media(prefers-reduced-motion: reduce) {
    .hero {
        animation: none;
    }

    .feature {
        transition: none;
    }
}
</style>

<div class="hero">

<svg class="road" viewBox="0 0 400 260"
preserveAspectRatio="xMidYMid slice">

<path d="M180 0 L220 0 L400 260 L0 260 Z"
fill="#77808a"/>

<path d="M180 0 L0 260 M220 0 L400 260"
stroke="#f5b942" stroke-width="3"/>

<path d="M200 0 V260"
stroke="#f1f5f9"
stroke-width="4"
stroke-dasharray="20 18"/>

<rect x="240" y="140" width="65" height="48"
fill="none" stroke="#f5b942" stroke-width="3"/>

<path d="M250 150 l20 15 -10 15 30 4"
stroke="#111" stroke-width="4" fill="none"/>

</svg>

<div class="eyebrow">
ROADVISION AI / INFRASTRUCTURE INTELLIGENCE
</div>

<h1>Smarter Roads.<br>Safer Tomorrow.</h1>

<p>
Detect, analyze and visualize road surface damage
using computer vision.
</p>

<div class="eyebrow">
V2.5 · ENHANCED INFERENCE · RESEARCH PROTOTYPE
</div>

</div>

<div class="features">

<div class="feature">
<b>01 / Damage Detection</b>
<span>Inspect road photographs for visible damage.</span>
</div>

<div class="feature">
<b>02 / YOLO Intelligence</b>
<span>Custom trained model with adjustable settings.</span>
</div>

<div class="feature">
<b>03 / Visual Analytics</b>
<span>Explore detections and export inspection results.</span>
</div>

</div>
""", unsafe_allow_html=True)

st.caption(
    "Academic research prototype · "
    "Not a certified road safety inspection system"
)

# Sidebar and detector instructions
with st.sidebar:

    st.markdown("### ROADVISION / AI")
    st.caption("INSPECTION CONTROL PANEL")

    st.header("Detection Settings")

    st.info(
        "Recommended starting settings:\n\n"
        "Confidence: 0.25\n\n"
        "IoU: 0.45\n\n"
        "Resolution: 640 px"
    )

    mode = st.radio("Detection mode", ["Smart Auto", "Fast", "High detail", "Advanced"], help="Smart Auto: automatic image analysis and conditional second passes. Fast: one pass at selected resolution. High detail: 960 px. Advanced: two resolutions, slower and experimental.")
    enhance = st.checkbox("Adaptive contrast (experimental)", value=False, help="May help low-contrast images but may also introduce false positives.")
    confidence = st.slider(
        "Minimum Confidence",
        min_value=0.05,
        max_value=0.95,
        value=0.25,
        step=0.05,
        format="%.2f",
        help=(
            "Minimum model score required to display a detection. "
            "Lower values may reveal more damage candidates "
            "but can increase false positives."
        )
    )

    st.caption(
        "0.25 = 25%. Try 0.15–0.20 for exploratory testing."
    )

    iou = st.slider(
        "Overlap Threshold (IoU)",
        min_value=0.10,
        max_value=0.90,
        value=0.45,
        step=0.05,
        help=(
            "Controls overlapping detection boxes. "
            "Lower values remove more overlapping boxes."
        )
    )

    st.caption(
        "Keep 0.45 unless duplicate boxes are a problem."
    )

    size = st.selectbox(
        "Inference Resolution",
        options=[320, 480, 640, 960],
        index=2,
        help=(
            "Higher resolution may help detect smaller damage "
            "but requires more processing time."
        )
    )

    st.caption(
        "640 px recommended. Try 960 px for smaller defects."
    )

    if mode == "Smart Auto":
        st.info("Automatic mode overrides manual confidence, IoU, resolution and contrast settings. Other modes retain manual controls.")
    if mode == "High detail":
        size = 960
    elif mode == "Advanced":
        size = 960
    st.caption(f"Effective resolution: {640 if mode == 'Advanced' else size}" + (" + 960 px" if mode == "Advanced" else " px"))

    if confidence < 0.25:
        st.warning(
            "Exploratory mode: Lower confidence settings "
            "may produce incorrect detections."
        )

    st.divider()

    with st.expander("Understanding the Settings"):

        st.markdown("""
        **Confidence Threshold**

        Controls the minimum detection score.

        - 0.05–0.15: Exploratory testing
        - 0.15–0.25: Sensitive detection
        - 0.25–0.50: More selective detection
        - Above 0.50: Strict filtering

        **IoU Threshold**

        Controls how overlapping detection boxes
        are suppressed.

        **Inference Resolution**

        - 320 px: Faster processing
        - 480 px: Moderate resolution
        - 640 px: Recommended starting point
        - 960 px: Higher detail, slower processing

        These settings do not retrain the model
        or guarantee higher accuracy.
        """)

    st.divider()

    st.caption("CPU inference · Custom YOLO weights")
    st.markdown("**Developed by Abhishek Kumar**")
    st.caption("SAIT · Computer Vision Research · 2026")


# Load the trained YOLO model
@st.cache_resource
def load_model(path, modified):
    return YOLO(path), threading.RLock()


model_path = Path(__file__).resolve().parent / "best.pt"

if not model_path.is_file():

    st.error(
        "Model file not found. Please add the trained "
        "best.pt file to the GitHub repository."
    )

    st.stop()


try:

    model, model_lock = load_model(
        str(model_path),
        model_path.stat().st_mtime_ns
    )

    model_classes = (
        model.names.values()
        if isinstance(model.names, dict)
        else model.names
    )

    st.caption(
        "Available model classes: "
        + ", ".join(str(v) for v in model_classes)
    )

except Exception as e:

    st.error(f"Model could not load: {e}")
    st.stop()


# Application tabs
workspace, research = st.tabs([
    "Detection Workspace",
    "Research & Evaluation"
])


with workspace:

    st.subheader("01 / Inspection Workspace")

    st.caption(
        "Upload a road photograph and inspect potential "
        "road surface damage."
    )

    # User instructions
    with st.expander(
        "How to Use RoadVision AI",
        expanded=True
    ):

        st.markdown("""
        **Step 1:** Upload a clear road photograph.

        **Step 2:** Select the recommended detector settings
        from the sidebar.

        **Step 3:** Click **Detect Road Damage**.

        **Step 4:** Review the original and annotated images.

        **Step 5:** Check the confidence scores and
        download your inspection results.

        **Troubleshooting:** If no damage is detected,
        try a clearer photograph, a lower confidence
        threshold or a higher inference resolution.
        """)

        st.caption(
            "Review levels are heuristic, not calibrated probabilities. Confidence is a model score, not measured "
            "accuracy or physical damage severity."
        )

    upload = st.file_uploader(
        "Upload a Road Photograph",
        type=["jpg", "jpeg", "png"],
        key="road",
        help="Upload a clear JPG or PNG image up to 10 MB."
    )

    if upload:

        try:

            # Validate uploaded image
            if upload.size > 10_000_000:
                raise ValueError(
                    "Maximum image size is 10 MB."
                )

            image = Image.open(
                io.BytesIO(upload.getvalue())
            )

            if image.width * image.height > 25_000_000:
                raise ValueError(
                    "Image exceeds 25 megapixels."
                )

            image = ImageOps.exif_transpose(
                image
            ).convert("RGB")

            image.thumbnail((1920, 1920))

            st.image(
                image,
                caption="Uploaded Road Photograph",
                width=500
            )

            # Cache only the latest result in this user's session.
            signature = ("smart-v1", hashlib.sha256(upload.getvalue()).hexdigest(), confidence, iou, size, mode, enhance, model_path.stat().st_mtime_ns)
            saved = st.session_state.get("road_result")
            if st.button("Detect Road Damage", type="primary"):
                if not saved or saved[0] != signature:
                    st.session_state.pop("road_result", None)
                    with st.spinner("Analyzing road surface damage..."):
                        start = time.perf_counter()
                        source = image
                        gray = cv2.cvtColor(np.asarray(image), cv2.COLOR_RGB2GRAY)
                        brightness = float(gray.mean())
                        contrast = float(gray.std())
                        sharpness = float(cv2.Laplacian(gray, cv2.CV_64F).var())
                        auto = mode == "Smart Auto"
                        def enhanced(img):
                            lab = cv2.cvtColor(np.asarray(img), cv2.COLOR_RGB2LAB)
                            l, a, b = cv2.split(lab)
                            l = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8,8)).apply(l)
                            return Image.fromarray(cv2.cvtColor(cv2.merge((l,a,b)), cv2.COLOR_LAB2RGB))
                        candidates = []
                        passes = []
                        effective_iou = .45 if auto else iou
                        def run_pass(img, resolution, threshold, tag):
                            passes.append(f"{tag}: {resolution}px / {threshold:.0%}")
                            result = model.predict(img, conf=threshold, iou=effective_iou, imgsz=resolution, device="cpu", verbose=False, max_det=100)[0]
                            if result.boxes is not None:
                                for box, cls, score in zip(result.boxes.xyxy.cpu().tolist(), result.boxes.cls.cpu().tolist(), result.boxes.conf.cpu().tolist()):
                                    candidates.append((box, int(cls), float(score), tag))
                        with model_lock:
                            if auto:
                                run_pass(image, 640, .10, "Original")
                                weak = not candidates or max(c[2] for c in candidates) < .50
                                difficult = contrast < 45 or brightness < 75 or brightness > 190
                                if weak or difficult or max(image.size) >= 1000:
                                    run_pass(image, 960, .10, "High detail")
                                if difficult or weak:
                                    run_pass(enhanced(image), 640, .10, "Contrast")
                            else:
                                source = enhanced(image) if enhance else image
                                for resolution in ([640, 960] if mode == "Advanced" else [size]):
                                    run_pass(source, resolution, confidence, str(resolution))
                        def overlap(a, b):
                            intersection = max(0, min(a[2],b[2])-max(a[0],b[0])) * max(0,min(a[3],b[3])-max(a[1],b[1]))
                            union = (a[2]-a[0])*(a[3]-a[1]) + (b[2]-b[0])*(b[3]-b[1]) - intersection
                            return intersection / union if union > 0 else 0
                        kept = []
                        support = []
                        for box, cls, score, tag in sorted(candidates, key=lambda x: x[2], reverse=True):
                            agreement = len({t for other,c,sc,t in candidates if c == cls and overlap(box,other) >= .45})
                            if auto and score < (.15 if agreement >= 2 else .25):
                                continue
                            if not any(cls == c and overlap(box, old) > effective_iou for old,c,_ in kept):
                                kept.append((box,cls,score))
                                support.append(agreement)
                        diagnostics = f"Brightness {brightness:.0f} | Contrast {contrast:.0f} | Sharpness {sharpness:.0f} | " + "; ".join(passes)
                        rows = []
                        output = image.copy()
                        draw = ImageDraw.Draw(output)
                        font = ImageFont.load_default()
                        for (box, cls, score), agreement in zip(kept, support):
                            name = str(model.names[cls])
                            level = "High" if score >= .75 else "Moderate" if score >= .5 else "Low" if score >= .25 else "Uncertain"
                            rows.append({"Damage class":name,"Confidence":score,"Review level":level,"Matching passes":agreement, **dict(zip(["x1","y1","x2","y2"], [round(v,1) for v in box]))})
                            color = "#f5b942" if score >= .25 else "#ff7777"
                            draw.rectangle(box, outline=color, width=max(2, image.width//400))
                            text = f"{name} {score:.1%}"
                            x,y = max(0,int(box[0])), max(0,int(box[1])-15)
                            bounds = draw.textbbox((x,y),text,font=font)
                            draw.rectangle(bounds,fill="#101419")
                            draw.text((x,y),text,fill=color,font=font)
                        buffer = io.BytesIO()
                        output.save(buffer, format="PNG")
                        st.session_state.road_result = (signature, rows, buffer.getvalue(), time.perf_counter()-start, diagnostics)
                else:
                    st.caption("Reusing identical inspection results.")
            saved = st.session_state.get("road_result")
            if saved and saved[0] != signature:
                st.warning("Image or settings changed. Run detection again to refresh results.")
            if saved and saved[0] == signature:
                _, rows, png, elapsed, diagnostics = saved
                conf_used, iou_used, size_used = confidence, iou, size
                st.caption(diagnostics)
                if mode == "Smart Auto":
                    st.caption("Auto filtering: 25% for single-pass candidates; 15% for candidates matching across passes. IoU 0.45. Agreement is not proof of correctness.")
                st.caption(f"Mode: {mode} | Contrast enhancement: {enhance} | Original processing time: {elapsed:.2f} s")
                if mode != "Smart Auto":
                    st.caption(
                    f"Results settings: "
                    f"Confidence {conf_used:.0%} | "
                    f"IoU {iou_used:.2f} | "
                    f"Resolution {'640 + 960' if mode == 'Advanced' else size_used} px"
                )

                df = pd.DataFrame(
                    rows,
                    columns=[
                        "Damage class",
                        "Confidence",
                        "Review level",
                        "Matching passes",
                        "x1",
                        "y1",
                        "x2",
                        "y2"
                    ]
                )

                # Detection summary
                a, b, c = st.columns(3)

                a.metric(
                    "Total Detections",
                    len(df)
                )

                b.metric(
                    "Damage Classes",
                    df["Damage class"].nunique()
                )

                c.metric(
                    "Mean Confidence",
                    f"{df['Confidence'].mean():.1%}"
                    if len(df)
                    else "—"
                )

                # Visual inspection
                st.subheader("02 / Visual Inspection")

                view = st.radio(
                    "Comparison View",
                    [
                        "Side by Side",
                        "Original",
                        "AI Detections"
                    ],
                    horizontal=True
                )

                if view == "Side by Side":

                    left, right = st.columns(2)

                    left.image(
                        image,
                        caption="Original Photograph"
                    )

                    right.image(
                        png,
                        caption="AI Annotated Detections"
                    )

                elif view == "Original":

                    st.image(
                        image,
                        caption="Original Photograph"
                    )

                else:

                    st.image(
                        png,
                        caption="AI Annotated Detections"
                    )

                # Detection analytics
                st.subheader("03 / Detection Analytics")

                if len(df):

                    st.bar_chart(
                        df["Damage class"].value_counts(),
                        color="#f5b942"
                    )

                    display_df = df.copy()

                    # Display confidence as percentages
                    display_df["Confidence"] = (
                        display_df["Confidence"].map(
                            lambda score: f"{score:.1%}"
                        )
                    )

                    st.dataframe(
                        display_df,
                        hide_index=True
                    )

                    # Warn users about uncertain detections
                    if (df["Confidence"] < 0.25).any():

                        st.warning(
                            "Some detections have confidence "
                            "below 25%. These are uncertain "
                            "damage candidates and require "
                            "manual verification."
                        )

                    else:

                        st.success(
                            "Detection completed. Review all "
                            "predictions before making decisions."
                        )

                    st.caption(
                        "Bounding box coordinates refer to "
                        "the resized input image."
                    )

                    st.caption(
                        "CSV exports retain raw confidence "
                        "scores between 0 and 1."
                    )

                else:

                    st.info(
                        "No damage detected above the selected "
                        "confidence threshold."
                    )

                    st.markdown("""
                    **Recommended next steps:**

                    - Try a clearer road photograph.
                    - Reduce confidence to 0.15–0.20.
                    - Try 960 px inference resolution.
                    - Run the detector again.

                    No detection does not prove that
                    the road is undamaged.
                    """)

                # Download inspection results
                st.subheader("04 / Export Results")

                col1, col2 = st.columns(2)

                with col1:

                    st.download_button(
                        label="Download Annotated Image",
                        data=png,
                        file_name="roadvision-detections.png",
                        mime="image/png"
                    )

                with col2:

                    st.download_button(
                        label="Download Detection CSV",
                        data=df.to_csv(index=False),
                        file_name="roadvision-detections.csv",
                        mime="text/csv"
                    )

        except Exception as e:

            st.error(
                f"Image processing or inference failed: {e}"
            )

    else:

        st.info(
            "Upload a road photograph to begin inspection."
        )


# Research and model evaluation
with research:

    st.subheader("Model Evaluation")
    st.info("Deployed model: V2 weights. V2.5 changes inference only; improved accuracy has not been established.")
    st.markdown("**V3 dataset preparation — completed, retraining pending**")
    st.dataframe(pd.DataFrame({"Split": ["Train", "Validation", "Test"], "Images": [7100,449,450]}), hide_index=True)
    st.caption("7,999 images passed basic image and annotation checks; 1,924 pothole training bounding boxes. These are dataset preparation results, not V3 model performance. GPU training and duplicate-content checks remain pending.")

    st.caption(
        "Evaluate the trained model using genuine "
        "YOLO training and validation results."
    )

    with st.expander("Model Performance and Limitations"):

        st.markdown("""
        RoadVision AI is an academic computer vision
        research prototype using a custom YOLO model.

        **Known limitations:**

        - Performance may vary with lighting and image quality.
        - Unfamiliar road surfaces may reduce detection accuracy.
        - Small defects may be difficult to identify.
        - Low confidence predictions may be incorrect.
        - Some road damage may remain undetected.

        **Future improvements:**

        - Additional representative training images.
        - Improved class balance.
        - Further model training and hyperparameter tuning.
        - Independent testing on Canadian road photographs.
        - Class-wise precision and recall evaluation.

        Detection confidence should not be interpreted
        as overall model accuracy.
        """)

    metrics = st.file_uploader(
        "Upload Training Results CSV",
        type=["csv"],
        key="metrics"
    )

    if metrics:

        try:

            if metrics.size > 2_000_000:
                raise ValueError("CSV file is too large.")

            results_df = pd.read_csv(metrics)

            results_df.columns = (
                results_df.columns.str.strip()
            )

            st.dataframe(results_df)

            cols = [
                c for c in
                results_df.select_dtypes("number").columns
                if "metrics/" in c or "loss" in c
            ]

            if cols:

                st.line_chart(
                    results_df.set_index("epoch")[cols]
                    if "epoch" in results_df
                    else results_df[cols]
                )

        except Exception as e:

            st.error(str(e))

    st.caption(
        "No evaluation scores are prefilled. "
        "Use actual held-out test results for "
        "model performance claims."
    )


# Application footer
st.divider()

st.markdown(
    """
    <div style="
        text-align:center;
        color:#9ca3af;
        padding:20px;
        font-size:13px;
    ">
        ROADVISION AI © 2026<br>
        Developed by Abhishek Kumar<br>
        Southern Alberta Institute of Technology<br>
        Computer Vision Research Project
    </div>
    """,
    unsafe_allow_html=True
)
