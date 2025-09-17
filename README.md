# AI-based Auto Recording of Animal Type Classification (ATC)

This Streamlit app automates extraction of key body-structure traits of cattle/buffalo from images and produces standardized ATC scores, with auto-recording to CSV/JSON for seamless integration with field workflows (e.g., BPA).

## Features
- Single-image and batch processing
- Automated segmentation and landmark approximations (OpenCV)
- Measurements: body length, height at withers, chest width, rump angle
- Scoring: standardized 0-100 trait scores + composite score
- Optional scaling to centimeters if a reference height is provided
- Auto-save to `data/results.csv` and `data/results.jsonl`

## Install
```bash
python -m venv .venv
. .venv/Scripts/activate  # Windows PowerShell
pip install -r requirements.txt
```

## Run
```bash
streamlit run app.py
```

## Usage Tips
- For best results, capture side-profile images in good lighting with the full animal in frame.
- If you know the approximate real height at withers (in cm), provide it in the sidebar to convert pixels to cm; otherwise, values are proportional to image size but scoring still works.
- Use the Records tab to download accumulated results or clear them.

## Notes
- The trait extraction is a practical baseline. For production, consider training a keypoint detector (e.g., DeepLabCut, HRNet, or a pose model) and calibrate scoring per breed standards under the RGM program.

# ATC