# YOLO Real-Time Face Detection

A Windows + VS Code mini project that uses a pretrained YOLO face-detection model and OpenCV to detect faces from a webcam.

## 1. Requirements
- Windows 10/11
- Python 3.10–3.12 recommended
- VS Code with the Python extension
- Working webcam and internet access for package/model download

## 2. Open the project
Extract this folder, open it in VS Code, then open Terminal → New Terminal.

## 3. Create and activate a virtual environment (PowerShell)
```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
```
If PowerShell blocks activation, run this for the current terminal:
```powershell
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
.\.venv\Scripts\Activate.ps1
```

## 4. Install packages
```powershell
python -m pip install --upgrade pip
pip install -r requirements.txt
```

## 5. Add a face-specific YOLO model
Download the YOLOv8n-Face PyTorch weights from the model provider's GitHub release link below, then place the downloaded file at:
`models/yolov8n-face-lindevs.pt`

Model download: https://github.com/lindevs/yolov8-face/releases/latest/download/yolov8n-face-lindevs.pt

Important: a standard `yolov8n.pt` COCO model is not a face detector. Use a face-specific model whose output class is face and whose architecture is supported by your installed Ultralytics version. Check the model provider's license and usage terms.

## 6. Run
```powershell
python main.py
```
The webcam window displays boxes and confidence values. Press **Q** to close it.

## 7. Troubleshooting
- **Model not found:** check the exact filename and `models` folder.
- **Webcam not opening:** close other camera apps; try changing `CAMERA_INDEX = 0` to `1`.
- **Package/import errors:** confirm `.venv` is active, then reinstall `pip install -r requirements.txt`.
- **Slow inference:** use a smaller face model, lower webcam resolution, or a supported GPU setup.

## Project workflow
Webcam frame → YOLO face detector → face bounding boxes + confidence → face count → display.
