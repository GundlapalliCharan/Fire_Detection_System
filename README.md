# Household Fire Detection System

Simple Streamlit frontend for the YOLO11 fire detection model (`best.pt`) with three classes:
- `fire`
- `normal_flame`
- `smoke`

## Setup & Run (Virtual Environment)

The project virtual environment is in `.venv`. To activate and run the app:

```powershell
.\.venv\Scripts\Activate.ps1
streamlit run app.py
```

Or run directly using the virtual environment Python without activating:

```powershell
.\.venv\Scripts\streamlit.exe run app.py
```

## Supported Inputs
- **Image**: Upload `.jpg`, `.jpeg`, `.png`, `.webp`, or `.bmp`
- **Video**: Upload `.mp4`, `.avi`, `.mov`, `.mkv`, or `.webm`
- **Live Stream / API**:
  - Local webcam index (`0`, `1`, ...)
  - RTSP / HTTP / MJPEG stream URLs
  - HTTP Snapshot API URLs (returns raw JPEG/PNG image bytes or JSON with base64 `image` / `frame` / `data`)
