# Household Fire Detection System

A real-time household fire detection application powered by a custom-trained **YOLO11s** model (`best.pt`) with a simple **Streamlit** frontend. It distinguishes between hazardous fires, safe everyday flames, and smoke across images, videos, and live feeds.

### Detection Classes
- **`fire`** — Uncontrolled or hazardous flames
- **`normal_flame`** — Controlled/safe flames (e.g., gas stove, candle)
- **`smoke`** — Indoor smoke

---

## Features & Supported Inputs
- **Image:** Upload `.jpg`, `.jpeg`, `.png`, `.webp`, or `.bmp`
- **Video:** Upload `.mp4`, `.avi`, `.mov`, `.mkv`, or `.webm`
- **Live Stream / API:**
  - Local webcam index (`0`, `1`, ...)
  - RTSP / HTTP / MJPEG stream URLs
  - HTTP Snapshot API URLs (returns raw JPEG/PNG image bytes or JSON with base64 `image` / `frame` / `data`)

---

## Model Performance (`best.pt`)

Evaluated on 642 validation images (1,023 total labeled instances):

| Class | Images | Instances | Precision | Recall | mAP@50 | mAP@50-95 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **all** | 642 | 1,023 | 0.766 | 0.629 | 0.674 | 0.357 |
| **fire** | 583 | 784 | 0.851 | 0.818 | 0.860 | 0.510 |
| **normal_flame** | 46 | 60 | 0.736 | 0.500 | 0.527 | 0.241 |
| **smoke** | 138 | 179 | 0.711 | 0.570 | 0.634 | 0.319 |

### Model Specs & Inference Speed (Tesla T4)
- **Fused Summary:** 100 layers · 9,413,961 parameters · 21.4 GFLOPs
- **Model Size:** `19.2 MB` (`best.pt`)
- **Speed per Image:** `0.3 ms` preprocess · `2.7 ms` inference · `1.2 ms` postprocess (~**4.2 ms** total per image)

---

## Model Training & Methodology

The model was trained in Google Colab using [Fire_Detection_System.ipynb](Fire_Detection_System.ipynb) on a custom household fire dataset exported from Roboflow (`household-fire-detector`, version 5, `yolov11` format).

- **Architecture:** [YOLO11s](https://docs.ultralytics.com/) (`yolo11s.pt`) — upgraded from YOLO11n to improve accuracy on harder classes (`smoke` and `normal_flame`).
- **Dataset Split:** 6,712 training images and 642 validation images (0 corrupt/background images).
- **Hardware & Environment:** NVIDIA Tesla T4 GPU (15 GB VRAM), Ultralytics `8.4.255`, PyTorch `2.14.1+cu130`, Python `3.13.18`.
- **Key Hyperparameters:**
  - Image size (`imgsz`): `512`
  - Batch size: `16`
  - Max epochs: `100` with early stopping (`patience=20`)
  - Optimizer: `auto` (resolved to `MuSGD`, `lr=0.01`, `momentum=0.9`)
  - Mixed precision (`amp`): Enabled
- **Training Outcome:** Early stopping triggered at **epoch 70** (1.594 hours total). Best weights were achieved at **epoch 50** and saved as `best.pt`.

---

## Setup & Run (Virtual Environment)

The project virtual environment is in `.venv`. Activate it and run the Streamlit app:

```powershell
.\.venv\Scripts\Activate.ps1
streamlit run app.py
