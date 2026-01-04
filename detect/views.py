import os
import cv2
import json
from datetime import datetime
from django.shortcuts import render
from django.http import JsonResponse
from django.views.decorators.csrf import csrf_exempt
from django.core.files.storage import default_storage
from ultralytics import YOLO
from easyocr import Reader

# ------------------ CONFIG ------------------
MODEL_PATH = "best.pt"  # put best.pt inside root folder (same level as manage.py)
OUTPUT_DIR = "license_plate_results"
JSON_FILE = f"{OUTPUT_DIR}/detections.json"
MIN_CONFIDENCE = 0.6

# Ensure output folder exists
os.makedirs(OUTPUT_DIR, exist_ok=True)

# Load YOLO model + OCR
model = YOLO(MODEL_PATH)
reader = Reader(['bn', 'en'])


# ------------------ JSON HELPERS ------------------
def load_existing_data():
    """Load saved detection records."""
    if os.path.exists(JSON_FILE):
        try:
            with open(JSON_FILE, 'r', encoding='utf-8') as f:
                return json.load(f)
        except json.JSONDecodeError:
            return {"detections": []}
    return {"detections": []}


def save_new_detection(plate_text):
    """Append new detection to detections.json."""
    data = load_existing_data()
    data["detections"].append({
        "plate": plate_text,
        "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    })

    with open(JSON_FILE, 'w', encoding='utf-8') as f:
        json.dump(data, f, indent=2, ensure_ascii=False)


# ------------------ PAGES ------------------
def home(request):
    """Main upload + detection page."""
    return render(request, "detect/index.html")


def reports_page(request):
    """Page displaying all stored reports."""
    return render(request, "detect/reports.html")


# ------------------ REPORTS API ------------------
def reports_data(request):
    """Return paginated detection records."""

    # Load existing data
    if not os.path.exists(JSON_FILE):
        return JsonResponse({"detections": [], "hasMore": False})

    with open(JSON_FILE, "r", encoding="utf-8") as f:
        data = json.load(f)

    detections = data.get("detections", [])

    # ---- PAGINATION ----
    page = int(request.GET.get("page", 1))
    limit = int(request.GET.get("limit", 10))

    start = (page - 1) * limit
    end = start + limit

    sliced = detections[start:end]
    has_more = end < len(detections)

    return JsonResponse({
        "detections": sliced,
        "page": page,
        "limit": limit,
        "total": len(detections),
        "hasMore": has_more,
    })

# ------------------ DETECTION API ------------------
@csrf_exempt
def detect_plate(request):
    """Handle image/video upload + YOLO plate detection + OCR."""
    if request.method != "POST":
        return JsonResponse({"error": "POST only"}, status=400)

    # Save uploaded file temporarily
    file = request.FILES['file']
    file_path = default_storage.save(file.name, file)
    full_path = default_storage.path(file_path)

    ext = os.path.splitext(full_path)[1].lower()
    plates = []

    # ------------------ IMAGE DETECTION ------------------
    if ext in [".jpg", ".jpeg", ".png", ".bmp"]:
        frame = cv2.imread(full_path)
        results = model(frame, verbose=False)

        for result in results:
            for box in result.boxes:
                if float(box.conf[0]) < MIN_CONFIDENCE:
                    continue

                x1, y1, x2, y2 = map(int, box.xyxy[0])
                crop = frame[y1:y2, x1:x2]

                gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
                text = reader.readtext(gray, detail=0)

                if text:
                    plate = " ".join(text)
                    plates.append(plate)
                    save_new_detection(plate)

    # ------------------ VIDEO DETECTION ------------------
    elif ext in [".mp4", ".avi", ".mov", ".mkv"]:
        cap = cv2.VideoCapture(full_path)
        processed = set()
        frame_count = 0

        while True:
            success, frame = cap.read()
            if not success:
                break

            frame_count += 1
            if frame_count % 3 != 0:
                continue  # skip frames for speed

            results = model(frame, verbose=False)

            for result in results:
                for box in result.boxes:
                    if float(box.conf[0]) < MIN_CONFIDENCE:
                        continue

                    x1, y1, x2, y2 = map(int, box.xyxy[0])
                    crop = frame[y1:y2, x1:x2]

                    gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
                    text = reader.readtext(gray, detail=0)

                    if text:
                        plate = " ".join(text)
                        if plate not in processed:
                            processed.add(plate)
                            plates.append(plate)
                            save_new_detection(plate)

        cap.release()

    return JsonResponse({"success": True, "plates": plates})
