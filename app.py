import base64
import os
import tempfile
import time
from pathlib import Path

# Keep Ultralytics config inside the workspace so restricted environments work cleanly.
os.environ.setdefault(
    "YOLO_CONFIG_DIR", str(Path(__file__).resolve().parent / ".ultralytics")
)

import cv2
import numpy as np
import requests
import streamlit as st
from PIL import Image
from ultralytics import YOLO

CLASS_NAMES = ("fire", "normal_flame", "smoke")

# Distinct BGR colors so hazards stand out from normal flames.
CLASS_COLORS_BGR = {
    "fire": (0, 0, 255),          # Red
    "normal_flame": (60, 180, 75),  # Green
    "smoke": (0, 165, 255),       # Orange
}

DISPLAY_LABELS = {
    "fire": "Fire",
    "normal_flame": "Normal Flame",
    "smoke": "Smoke",
}


@st.cache_resource
def load_model(model_path: str) -> YOLO:
    """Load and cache the YOLO11 model weights."""
    return YOLO(model_path)


def run_detection(
    model: YOLO,
    frame_bgr: np.ndarray,
    conf: float,
    iou: float,
    selected_classes: list[str],
) -> tuple[np.ndarray, dict[str, int], list[dict]]:
    """Run YOLO11 inference on a BGR frame and draw color-coded bounding boxes."""
    counts = {name: 0 for name in CLASS_NAMES}
    detections: list[dict] = []

    if not selected_classes:
        return cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB), counts, detections

    model_names = model.names
    class_ids = [
        idx for idx, name in model_names.items() if name in selected_classes
    ]

    results = model.predict(
        source=frame_bgr,
        conf=conf,
        iou=iou,
        classes=class_ids if class_ids else None,
        verbose=False,
    )

    annotated = frame_bgr.copy()
    if results:
        boxes = results[0].boxes
        if boxes is not None and len(boxes) > 0:
            for box in boxes:
                cls_id = int(box.cls[0].item())
                cls_name = model_names.get(cls_id, str(cls_id))
                score = float(box.conf[0].item())
                x1, y1, x2, y2 = map(int, box.xyxy[0].tolist())

                if cls_name in counts:
                    counts[cls_name] += 1

                detections.append(
                    {
                        "Class": cls_name,
                        "Confidence": round(score, 3),
                        "BBox (x1, y1, x2, y2)": f"({x1}, {y1}, {x2}, {y2})",
                    }
                )

                color = CLASS_COLORS_BGR.get(cls_name, (255, 255, 255))
                cv2.rectangle(annotated, (x1, y1), (x2, y2), color, 2)

                label = f"{cls_name} {score:.2f}"
                (tw, th), baseline = cv2.getTextSize(
                    label, cv2.FONT_HERSHEY_SIMPLEX, 0.55, 2
                )
                label_y = max(y1, th + 6)
                cv2.rectangle(
                    annotated,
                    (x1, label_y - th - 6),
                    (x1 + tw + 6, label_y + baseline - 2),
                    color,
                    -1,
                )
                cv2.putText(
                    annotated,
                    label,
                    (x1 + 3, label_y - 4),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.55,
                    (255, 255, 255),
                    2,
                    cv2.LINE_AA,
                )

    annotated_rgb = cv2.cvtColor(annotated, cv2.COLOR_BGR2RGB)
    return annotated_rgb, counts, detections


def render_status(container, counts: dict[str, int]) -> None:
    """Render alert banner and class count metrics inside a container."""
    with container.container():
        if counts["fire"] > 0:
            st.error("ALERT: Fire detected!")
        elif counts["smoke"] > 0:
            st.warning("WARNING: Smoke detected!")
        elif counts["normal_flame"] > 0:
            st.info("Normal flame detected (no fire/smoke alert).")
        else:
            st.success("Clear: No fire, smoke, or flame detected.")

        cols = st.columns(3)
        for col, cls_name in zip(cols, CLASS_NAMES):
            col.metric(DISPLAY_LABELS[cls_name], counts[cls_name])


def fetch_snapshot_frame(url: str, timeout: float = 3.0) -> np.ndarray | None:
    """Fetch a single frame from an HTTP snapshot API (raw image or JSON base64)."""
    resp = requests.get(url, timeout=timeout)
    resp.raise_for_status()

    content_type = resp.headers.get("Content-Type", "").lower()
    if "application/json" in content_type:
        payload = resp.json()
        b64_data = (
            payload.get("image")
            or payload.get("frame")
            or payload.get("data")
        )
        if not b64_data:
            raise ValueError("JSON response must include 'image', 'frame', or 'data'.")
        if "," in b64_data:
            b64_data = b64_data.split(",", 1)[1]
        img_bytes = base64.b64decode(b64_data)
    else:
        img_bytes = resp.content

    arr = np.frombuffer(img_bytes, dtype=np.uint8)
    return cv2.imdecode(arr, cv2.IMREAD_COLOR)


def main() -> None:
    st.set_page_config(
        page_title="Fire Detection (YOLO11)",
        page_icon="🔥",
        layout="wide",
    )

    st.title("Household Fire Detection System")
    st.caption("YOLO11 detection for `fire`, `normal_flame`, and `smoke`.")

    default_weights = str(Path(__file__).resolve().parent / "best.pt")

    with st.sidebar:
        st.header("Settings")
        model_path = st.text_input("Model weights path", value=default_weights)
        conf_threshold = st.slider("Confidence threshold", 0.05, 0.95, 0.25, 0.05)
        iou_threshold = st.slider("IoU threshold", 0.10, 0.90, 0.45, 0.05)
        selected_classes = st.multiselect(
            "Classes to detect",
            options=list(CLASS_NAMES),
            default=list(CLASS_NAMES),
        )
        st.divider()
        st.markdown(
            "**Legend**\n"
            "- Red: `fire`\n"
            "- Orange: `smoke`\n"
            "- Green: `normal_flame`"
        )

    if not Path(model_path).exists():
        st.error(f"Model weights not found at: `{model_path}`")
        st.stop()

    model = load_model(model_path)

    tab_image, tab_video, tab_live = st.tabs(
        ["Image", "Video", "Live Stream / API"]
    )

    # --- 1. Image Tab ---
    with tab_image:
        uploaded_img = st.file_uploader(
            "Upload an image",
            type=["jpg", "jpeg", "png", "webp", "bmp"],
        )
        if uploaded_img is not None:
            pil_img = Image.open(uploaded_img).convert("RGB")
            frame_bgr = cv2.cvtColor(np.array(pil_img), cv2.COLOR_RGB2BGR)

            annotated_rgb, counts, detections = run_detection(
                model, frame_bgr, conf_threshold, iou_threshold, selected_classes
            )

            status_box = st.empty()
            render_status(status_box, counts)

            col_orig, col_det = st.columns(2)
            with col_orig:
                st.subheader("Original")
                st.image(pil_img, use_container_width=True)
            with col_det:
                st.subheader("Detected")
                st.image(annotated_rgb, use_container_width=True)

            if detections:
                st.subheader("Detections")
                st.dataframe(detections, use_container_width=True, hide_index=True)

    # --- 2. Video Tab ---
    with tab_video:
        uploaded_vid = st.file_uploader(
            "Upload a video",
            type=["mp4", "avi", "mov", "mkv", "webm"],
        )
        frame_stride = st.slider(
            "Process every N frames (higher = faster)", 1, 10, 2
        )

        if uploaded_vid is not None:
            col_start, col_stop = st.columns(2)
            run_video = col_start.button("Start Video Detection", type="primary")
            stop_video = col_stop.button("Stop Video")

            if stop_video:
                st.session_state["video_stop"] = True
            if run_video:
                st.session_state["video_stop"] = False

                suffix = Path(uploaded_vid.name).suffix or ".mp4"
                tmp_file = tempfile.NamedTemporaryFile(delete=False, suffix=suffix)
                try:
                    tmp_file.write(uploaded_vid.read())
                    tmp_file.close()

                    cap = cv2.VideoCapture(tmp_file.name)
                    if not cap.isOpened():
                        st.error("Unable to open the uploaded video.")
                    else:
                        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) or 0
                        progress = st.progress(0.0)
                        status_box = st.empty()
                        frame_box = st.empty()

                        max_counts = {name: 0 for name in CLASS_NAMES}
                        frame_idx = 0

                        while cap.isOpened() and not st.session_state.get("video_stop"):
                            ok, frame_bgr = cap.read()
                            if not ok:
                                break
                            frame_idx += 1

                            if frame_idx % frame_stride != 0:
                                continue

                            annotated_rgb, counts, _ = run_detection(
                                model,
                                frame_bgr,
                                conf_threshold,
                                iou_threshold,
                                selected_classes,
                            )
                            for k in CLASS_NAMES:
                                max_counts[k] = max(max_counts[k], counts[k])

                            render_status(status_box, counts)
                            frame_box.image(annotated_rgb, use_container_width=True)

                            if total_frames > 0:
                                progress.progress(min(frame_idx / total_frames, 1.0))

                        cap.release()
                        progress.progress(1.0)
                        st.caption(
                            f"Peak detections per frame — "
                            f"Fire: {max_counts['fire']} | "
                            f"Normal Flame: {max_counts['normal_flame']} | "
                            f"Smoke: {max_counts['smoke']}"
                        )
                finally:
                    if os.path.exists(tmp_file.name):
                        os.remove(tmp_file.name)

    # --- 3. Live Stream / API Tab ---
    with tab_live:
        source_mode = st.radio(
            "Stream Source",
            options=[
                "Webcam",
                "Stream URL (RTSP / HTTP / MJPEG)",
                "Snapshot API URL (HTTP Polling)",
            ],
            horizontal=True,
        )

        if source_mode == "Webcam":
            cam_index = st.number_input(
                "Camera index", min_value=0, max_value=10, value=0, step=1
            )
            stream_source: int | str = int(cam_index)
            poll_interval = 0.0
        elif source_mode == "Stream URL (RTSP / HTTP / MJPEG)":
            stream_source = st.text_input(
                "Stream URL",
                placeholder="rtsp://user:pass@ip:port/stream or http://ip:port/video",
            )
            poll_interval = 0.0
        else:
            stream_source = st.text_input(
                "Snapshot API endpoint URL",
                placeholder="http://localhost:8000/frame.jpg",
            )
            poll_interval = st.slider(
                "Polling interval (seconds)", 0.05, 2.0, 0.2, 0.05
            )

        c1, c2 = st.columns(2)
        if c1.button("Start Live Detection", type="primary"):
            st.session_state["live_running"] = True
        if c2.button("Stop Live Detection"):
            st.session_state["live_running"] = False

        status_box = st.empty()
        frame_box = st.empty()

        if st.session_state.get("live_running"):
            if isinstance(stream_source, str) and not stream_source.strip():
                st.warning("Please enter a stream or API URL before starting.")
                st.session_state["live_running"] = False
            elif source_mode == "Snapshot API URL (HTTP Polling)":
                try:
                    while st.session_state.get("live_running"):
                        frame_bgr = fetch_snapshot_frame(stream_source.strip())
                        if frame_bgr is None:
                            st.error("Failed to decode image from snapshot API.")
                            break
                        annotated_rgb, counts, _ = run_detection(
                            model,
                            frame_bgr,
                            conf_threshold,
                            iou_threshold,
                            selected_classes,
                        )
                        render_status(status_box, counts)
                        frame_box.image(annotated_rgb, use_container_width=True)
                        time.sleep(poll_interval)
                except Exception as exc:
                    st.error(f"API stream error: {exc}")
                    st.session_state["live_running"] = False
            else:
                cap = cv2.VideoCapture(stream_source)
                if not cap.isOpened():
                    st.error(f"Unable to open stream source: `{stream_source}`")
                    st.session_state["live_running"] = False
                else:
                    try:
                        while st.session_state.get("live_running") and cap.isOpened():
                            ok, frame_bgr = cap.read()
                            if not ok:
                                st.warning("Stream ended or frame could not be read.")
                                break
                            annotated_rgb, counts, _ = run_detection(
                                model,
                                frame_bgr,
                                conf_threshold,
                                iou_threshold,
                                selected_classes,
                            )
                            render_status(status_box, counts)
                            frame_box.image(annotated_rgb, use_container_width=True)
                    finally:
                        cap.release()


if __name__ == "__main__":
    main()
