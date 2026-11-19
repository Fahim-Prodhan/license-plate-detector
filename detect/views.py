import os
import re
import time
import difflib
import unicodedata
from collections import Counter
import cv2
import torch
import json
import numpy as np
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
MIN_DETECT_CONFIDENCE = 0.4   # lower so tilted plates are still found (regex rejects false hits)
ROTATION_ANGLES = [-10, 10, -20, 20]   # extra OCR attempts for tilted plates (uploads)
LIVE_ANGLES = [0, -12, 0, 12, 0, -20, 0, 20]  # interleave 0° every other frame on miss
_live_angle_state = {"idx": 0, "last_miss": 0.0}
LIVE_COOLDOWN_SECONDS = 30
MIN_OCR_CONFIDENCE = 0.15     # allow lower-confidence Bengali OCR tokens; PLATE_RE filters noise
LIVE_CONFIRM_FRAMES = 1       # save on the first matching frame (raise for stricter voting)
PENDING_TTL_SECONDS = 10      # votes expire if not seen again within this time

VEHICLE_REGISTRATION_AREAS = [
    unicodedata.normalize("NFC", area)
    for area in [
        "ঢাকা",
        "ঢাকা মেট্রো",
        "টাঙ্গাইল",
        "জামালপুর",
        "ময়মনসিংহ",
        "ফরিদপুর",
        "চট্টগ্রাম",
        "চট্ট মেট্রো",
        "রাঙ্গামাটি",
        "বান্দরবান",
        "খাগড়াছড়ি",
        "নোয়াখালী",
        "কুমিল্লা",
        "সিলেট",
        "সিলেট মেট্রো",
        "রাজশাহী",
        "রাজ মেট্রো",
        "পাবনা",
        "দিনাজপুর",
        "বগুড়া",
        "রংপুর",
        "রং মেট্রো",
        "খুলনা",
        "খুলনা মেট্রো",
        "যশোর",
        "বরিশাল",
        "বরি মেট্রো",
        "কুষ্টিয়া",
        "পটুয়াখালী",
        "কক্সবাজার",
        "ব্রাহ্মণবাড়িয়া",
        "চাঁদপুর",
        "ফেনী",
        "লক্ষ্মীপুর",
        "গাজীপুর",
        "গাজী মেট্রো",
        "নারায়ণগঞ্জ",
        "নরসিংদী",
        "মুন্সীগঞ্জ",
        "মানিকগঞ্জ",
        "শরীয়তপুর",
        "মাদারীপুর",
        "গোপালগঞ্জ",
        "রাজবাড়ী",
        "কিশোরগঞ্জ",
        "নেত্রকোনা",
        "শেরপুর",
        "চুয়াডাঙ্গা",
        "মেহেরপুর",
        "ঝিনাইদহ",
        "মাগুরা",
        "নড়াইল",
        "বাগেরহাট",
        "সাতক্ষীরা",
        "বরগুনা",
        "ভোলা",
        "ঝালকাঠি",
        "পিরোজপুর",
        "নাটোর",
        "নওগাঁ",
        "জয়পুরহাট",
        "চাঁপাইনবাবগঞ্জ",
        "সিরাজগঞ্জ",
        "লালমনিরহাট",
        "নীলফামারী",
        "গাইবান্ধা",
        "কুড়িগ্রাম",
        "পঞ্চগড়",
        "ঠাকুরগাঁও",
        "হবিগঞ্জ",
        "মৌলভীবাজার",
        "সুনামগঞ্জ",
    ]
]
SERIES_LETTERS = "অইউএকখগঘঙচছজঝটঠডঢতথদধনপফবভমযরলশষসহ"
# Map Bengali digits to ASCII digits for matching
DIGIT_MAP = str.maketrans("০১২৩৪৫৬৭৮৯", "0123456789")
TO_BENGALI = str.maketrans("0123456789", "০১২৩৪৫৬৭৮৯")

# Match longer metro names (e.g. "ঢাকা মেট্রো") before single-word districts (e.g. "ঢাকা")
AREA_PATTERN = "|".join(
    re.escape(area)
    for area in sorted(VEHICLE_REGISTRATION_AREAS, key=len, reverse=True)
)
# <area> [-/space] <letter> [<space>] XX[- or space]XXXX
PLATE_RE = re.compile(
    rf"(?<![\u0980-\u09FF])({AREA_PATTERN})\s*-?\s*"
    rf"([{SERIES_LETTERS}])\s*(?<!\d)(\d{{2}})\s*[-–—\s]\s*(\d{{4}})(?!\d)"
)
# Fallback regex for minor OCR typos in known registration areas
CANDIDATE_PLATE_RE = re.compile(
    rf"(?P<prefix>[\u0980-\u09FF][\u0980-\u09FF1\s]*?)(?:\s+|-+\s*)"
    rf"(?P<letter>[{SERIES_LETTERS}])\s*(?<!\d)(?P<d1>\d{{2}})\s*[-–—\s]\s*(?P<d2>\d{{4}})(?!\d)"
)

# Ensure output folder exists
os.makedirs(OUTPUT_DIR, exist_ok=True)

# Load YOLO model + OCR
USE_GPU = torch.cuda.is_available()
print(f"[detect] Using {'GPU: ' + torch.cuda.get_device_name(0) if USE_GPU else 'CPU'}")
model = YOLO(MODEL_PATH)
reader = Reader(['bn', 'en'], gpu=USE_GPU)

# In-memory cooldown tracker for live camera deduplication: {plate_text: epoch_seconds}
recent_live_detections = {}
# Pending multi-frame votes: {number: {"count", "texts", "last"}}
pending_live = {}
# Recently OCR'd plate boxes for live mode (skips repeated OCR on a stationary plate)
live_box_cache = []
LIVE_BOX_CACHE_TTL = 3        # seconds
LIVE_YOLO_IMGSZ = 640         # YOLO input size for live (480 is faster but misses tilted plates)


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
    """Return paginated detection records in LIFO order with optional search."""

    data = load_existing_data()

    detections = list(reversed([
        {**d, "index": i} for i, d in enumerate(data.get("detections", []))
    ]))

    q = request.GET.get("q", "").strip().lower()
    if q:
        detections = [
            d for d in detections
            if q in d.get("plate", "").lower() or q in d.get("timestamp", "").lower()
        ]

    # ---- PAGINATION ----
    page = max(1, int(request.GET.get("page", 1)))
    limit = max(1, int(request.GET.get("limit", 10)))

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


@csrf_exempt
def delete_report(request):
    """Delete a single detection record from detections.json."""
    if request.method not in ("POST", "DELETE"):
        return JsonResponse({"success": False, "error": "POST or DELETE only"}, status=400)

    try:
        payload = json.loads(request.body.decode("utf-8") or "{}")
    except (UnicodeDecodeError, json.JSONDecodeError):
        return JsonResponse({"success": False, "error": "Invalid JSON body"}, status=400)

    idx = payload.get("index")
    plate = payload.get("plate")
    timestamp = payload.get("timestamp")

    data = load_existing_data()
    detections = data.get("detections", [])

    removed = False
    if (
        isinstance(idx, int)
        and not isinstance(idx, bool)
        and 0 <= idx < len(detections)
        and detections[idx].get("plate") == plate
        and detections[idx].get("timestamp") == timestamp
    ):
        detections.pop(idx)
        removed = True
    else:
        for i in range(len(detections) - 1, -1, -1):
            if detections[i].get("plate") == plate and detections[i].get("timestamp") == timestamp:
                detections.pop(i)
                removed = True
                break

    if not removed:
        return JsonResponse({"success": False, "error": "Record not found"}, status=404)

    data["detections"] = detections
    with open(JSON_FILE, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2, ensure_ascii=False)

    return JsonResponse({"success": True, "total": len(detections)})

def _iou(a, b):
    ix1, iy1 = max(a[0], b[0]), max(a[1], b[1])
    ix2, iy2 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0, ix2 - ix1) * max(0, iy2 - iy1)
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / union if union > 0 else 0.0


def _cached_plate(bbox, now):
    """Return a recently-read plate whose box overlaps this one (live mode only)."""
    for entry in live_box_cache:
        if now - entry["time"] <= LIVE_BOX_CACHE_TTL and _iou(bbox, entry["bbox"]) >= 0.6:
            entry["bbox"] = bbox
            entry["time"] = now
            return entry
    return None


def process_frame(frame, live=False):
    """Run YOLO plate detection and EasyOCR on a single BGR frame."""
    detections = []
    if frame is None:
        return detections

    height, width = frame.shape[:2]
    device = 0 if USE_GPU else "cpu"
    with torch.inference_mode():
        results = (
            model(frame, verbose=False, imgsz=LIVE_YOLO_IMGSZ, device=device)
            if live
            else model(frame, verbose=False, device=device)
        )
    now = time.time()

    if live:
        live_box_cache[:] = [e for e in live_box_cache if now - e["time"] <= LIVE_BOX_CACHE_TTL]

    for result in results:
        for box in result.boxes:
            conf = float(box.conf[0])
            if conf < MIN_DETECT_CONFIDENCE:
                continue

            x1, y1, x2, y2 = map(int, box.xyxy[0])
            x1 = max(0, min(x1, width))
            y1 = max(0, min(y1, height))
            x2 = max(0, min(x2, width))
            y2 = max(0, min(y2, height))

            if x2 <= x1 or y2 <= y1:
                continue

            bbox = [x1, y1, x2, y2]

            # Same plate box as a moment ago: reuse the OCR result, skip the slow OCR step
            if live:
                cached = _cached_plate(bbox, now)
                if cached:
                    detections.append({
                        "plate": cached["plate"],
                        "number": cached["number"],
                        "status": "matched",
                        "confidence": round(conf, 2),
                        "bbox": bbox,
                    })
                    continue

            # Pad the crop a little so tilted plate edges are not cut off
            pad_x = int((x2 - x1) * 0.08)
            pad_y = int((y2 - y1) * 0.15)
            crop = frame[max(0, y1 - pad_y):min(height, y2 + pad_y),
                         max(0, x1 - pad_x):min(width, x2 + pad_x)]
            normalized, raw_text = read_plate(crop, try_all=not live)
            if normalized:
                plate, number = normalized
                detections.append({
                    "plate": plate,
                    "number": number,
                    "status": "matched",
                    "confidence": round(conf, 2),
                    "bbox": bbox,
                })
                if live:
                    live_box_cache.append({"bbox": bbox, "plate": plate, "number": number, "time": now})
            elif live:
                detections.append({
                    "plate": None,
                    "number": None,
                    "status": "reading",
                    "raw_text": raw_text,
                    "confidence": round(conf, 2),
                    "bbox": bbox,
                })

    return detections


def rotate_image(img, angle):
    """Rotate around the centre, enlarging the canvas so nothing is cut off."""
    h, w = img.shape[:2]
    m = cv2.getRotationMatrix2D((w / 2, h / 2), angle, 1.0)
    cos, sin = abs(m[0, 0]), abs(m[0, 1])
    new_w, new_h = int(h * sin + w * cos), int(h * cos + w * sin)
    m[0, 2] += new_w / 2 - w / 2
    m[1, 2] += new_h / 2 - h / 2
    return cv2.warpAffine(img, m, (new_w, new_h), flags=cv2.INTER_CUBIC,
                          borderMode=cv2.BORDER_REPLICATE)


def _sort_ocr_boxes(ocr_results):
    """Filter low-confidence OCR boxes and order them top-to-bottom, left-to-right."""
    items = []
    for bbox, text, prob in ocr_results:
        if prob < MIN_OCR_CONFIDENCE:
            continue
        ys = [pt[1] for pt in bbox]
        xs = [pt[0] for pt in bbox]
        y_center = (min(ys) + max(ys)) / 2.0
        x_min = min(xs)
        box_h = max(ys) - min(ys)
        items.append((y_center, x_min, box_h, text))

    if not items:
        return []

    items.sort(key=lambda item: item[0])
    rows = []
    for item in items:
        y_center, _x_min, box_h, _text = item
        if rows and abs(y_center - rows[-1]["y"]) <= max(10.0, 0.5 * rows[-1]["h"]):
            rows[-1]["items"].append(item)
            rows[-1]["h"] = max(rows[-1]["h"], box_h)
        else:
            rows.append({"y": y_center, "h": box_h, "items": [item]})

    ordered = []
    for row in rows:
        row["items"].sort(key=lambda item: item[1])
        ordered.extend(item[3] for item in row["items"])
    return ordered


def _ocr_normalize(crop):
    gray = preprocess_crop(crop)
    with torch.inference_mode():
        ocr = reader.readtext(gray, detail=1)
    words = _sort_ocr_boxes(ocr)
    raw_text = " ".join(words).strip()
    return normalize_plate(words), raw_text


def read_plate(crop, try_all=False):
    """
    OCR a plate crop. For uploads (try_all=True), try straight then rotated copies.
    For live mode (try_all=False), run only 1 OCR pass per frame cycling through LIVE_ANGLES.
    Returns (normalized, raw_text).
    """
    if try_all:
        result, raw = _ocr_normalize(crop)
        if result:
            return result, raw
        best_raw = raw
        for angle in ROTATION_ANGLES:
            result, r = _ocr_normalize(rotate_image(crop, angle))
            if not best_raw and r:
                best_raw = r
            if result:
                return result, r
        return None, best_raw

    now = time.time()
    if now - _live_angle_state["last_miss"] > 1.5:
        _live_angle_state["idx"] = 0

    angle = LIVE_ANGLES[_live_angle_state["idx"]]
    target = crop if angle == 0 else rotate_image(crop, angle)
    result, raw = _ocr_normalize(target)
    if result:
        _live_angle_state["idx"] = 0
        return result, raw

    _live_angle_state["idx"] = (_live_angle_state["idx"] + 1) % len(LIVE_ANGLES)
    _live_angle_state["last_miss"] = now
    return None, raw


# ------------------ PLATE VALIDATION / NORMALIZATION ------------------
def preprocess_crop(crop):
    """Upscale, denoise and boost contrast of a plate crop before OCR."""
    h, w = crop.shape[:2]
    if w < 300:
        scale = 300 / float(w)
        crop = cv2.resize(crop, (300, max(1, int(h * scale))), interpolation=cv2.INTER_CUBIC)
    gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    return clahe.apply(gray)


def _match_registration_area(prefix):
    """Snap a slightly misread area prefix to one of VEHICLE_REGISTRATION_AREAS."""
    tokens = prefix.split()
    candidates = []
    if len(tokens) >= 2:
        candidates.append(" ".join(tokens[-2:]))
    if tokens:
        candidates.append(tokens[-1])

    best_area = None
    best_score = 0.0
    for cand in candidates:
        matches = difflib.get_close_matches(cand, VEHICLE_REGISTRATION_AREAS, n=1, cutoff=0.78)
        if matches:
            score = difflib.SequenceMatcher(None, cand, matches[0]).ratio()
            if score > best_score:
                best_score = score
                best_area = matches[0]
    return best_area


def normalize_plate(words):
    """
    Strict match: <official BRTA area> <letter> XX-XXXX (e.g. ঢাকা মেট্রো হ ১৩-৩৫৭৬).
    Returns (plate_text, number) or None if the text does not match a valid area and plate format.
    """
    text = unicodedata.normalize("NFC", " ".join(words))
    text = re.sub(r"[|()\[\]{}.,_:;'\"`~!@#$%^&*+=<>/\\?]", " ", text)
    text = re.sub(r"\s+", " ", text.translate(DIGIT_MAP)).strip()

    m = PLATE_RE.search(text)
    if m:
        area, letter, d1, d2 = m.groups()
    else:
        m = CANDIDATE_PLATE_RE.search(text)
        if not m:
            return None
        area = _match_registration_area(m.group("prefix"))
        if not area:
            return None
        letter, d1, d2 = m.group("letter"), m.group("d1"), m.group("d2")

    number = f"{d1}-{d2}"
    plate = f"{area} {letter} {number.translate(TO_BENGALI)}"
    return plate, number


def register_live_plate(number, plate_text):
    """
    Multi-frame voting + cooldown. Returns the best plate text to save,
    or None if it is not yet confirmed / still in cooldown.
    """
    now = time.time()

    for n in [n for n, ts in recent_live_detections.items() if now - ts >= LIVE_COOLDOWN_SECONDS]:
        del recent_live_detections[n]
    for n in [n for n, v in pending_live.items() if now - v["last"] >= PENDING_TTL_SECONDS]:
        del pending_live[n]

    if number in recent_live_detections:
        return None

    entry = pending_live.setdefault(number, {"count": 0, "texts": Counter(), "last": now})
    entry["count"] += 1
    entry["last"] = now
    entry["texts"][plate_text] += 1

    if entry["count"] < LIVE_CONFIRM_FRAMES:
        return None

    # Prefer the most complete text (city + metro + series), then the most frequent
    best = max(entry["texts"].items(), key=lambda kv: (len(kv[0].split()), kv[1]))[0]
    del pending_live[number]
    recent_live_detections[number] = now
    return best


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
        for item in process_frame(frame):
            plate = item["plate"]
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

            for item in process_frame(frame):
                plate = item["plate"]
                if plate not in processed:
                    processed.add(plate)
                    plates.append(plate)
                    save_new_detection(plate)

        cap.release()

    return JsonResponse({"success": True, "plates": plates})


@csrf_exempt
def detect_live_frame(request):
    """Handle in-memory live camera frame detection + OCR with cooldown deduplication."""
    if request.method != "POST":
        return JsonResponse({"error": "POST only"}, status=400)

    frame_file = request.FILES.get("frame") or request.FILES.get("file")
    if not frame_file:
        return JsonResponse({"error": "No frame uploaded"}, status=400)

    file_bytes = np.frombuffer(frame_file.read(), np.uint8)
    frame = cv2.imdecode(file_bytes, cv2.IMREAD_COLOR)
    if frame is None:
        return JsonResponse({"error": "Invalid image frame"}, status=400)

    raw_detections = process_frame(frame, live=True)
    now_str = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

    for item in raw_detections:
        if item.get("plate"):
            best = register_live_plate(item["number"], item["plate"])
            saved = best is not None
            if saved:
                save_new_detection(best)
                item["plate"] = best
        else:
            saved = False
        item["saved"] = saved
        item["timestamp"] = now_str

    return JsonResponse({
        "success": True,
        "detections": raw_detections,
        "plates": [d["plate"] for d in raw_detections if d.get("plate")],
    })
