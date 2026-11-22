"""OCR wrapper, auto-rotation and field extraction."""
import logging
import re
import cv2
import numpy as np
import easyocr

log = logging.getLogger(__name__)
_reader = None


def get_reader():
    global _reader
    if _reader is None:
        _reader = easyocr.Reader(["en"], gpu=False)  # gpu=True if you have CUDA
    return _reader


def run_ocr(img: np.ndarray):
    """Return list of (bbox, text, confidence)."""
    return get_reader().readtext(img)


def _mean_conf(results) -> float:
    return float(np.mean([r[2] for r in results])) if results else 0.0


def auto_rotate(img: np.ndarray):
    """Try 0 and 180 degrees, keep the orientation OCR is most confident about."""
    best_img, best_res, best_score = img, [], -1.0
    for code in (None, cv2.ROTATE_180):
        cand = img if code is None else cv2.rotate(img, code)
        res = run_ocr(cand)
        score = _mean_conf(res) * np.log1p(len(res))
        if score > best_score:
            best_img, best_res, best_score = cand, res, score
    return best_img, best_res


# --- Field extraction -------------------------------------------------------
FIELD_KEYS = ["licence_number", "name", "date_of_birth", "expiry_date"]

# Adjust date format after you see a real card (DD/MM/YYYY? DD.MM.YYYY? YYYY-MM-DD?)
DATE_RE = r"\d{2}\s*[./\-]\s*\d{2}\s*[./\-]\s*\d{4}|\d{4}\s*[./\-]\s*\d{2}\s*[./\-]\s*\d{2}"

# Label keywords as they are likely to be printed (lowercase, partial matches ok)
LABELS = {
    "licence_number": ["licence number", "license number", "licence no",
                       "license no", "lic no", "lic. no"],
    "name":           ["name"],
    "date_of_birth":  ["date of birth", "birth", "dob"],
    "expiry_date":    ["expiry date", "expiry", "expires", "date of expiry"],
}


def _center(bbox):
    return np.array(bbox).mean(axis=0)


def _clean_date(text: str):
    m = re.search(DATE_RE, text)
    return re.sub(r"\s+", "", m.group(0)) if m else None


def _clean_licence(text: str) -> str:
    # Licence numbers are usually uppercase letters + digits, no spaces
    return re.sub(r"[^A-Z0-9\-]", "", text.upper().replace(" ", ""))


def _clean_name(text: str) -> str:
    return re.sub(r"[^A-Za-z .'\-]", "", text).strip().upper()


def _value_near_label(label_item, items):
    """Text on the same line to the right, else the nearest line below."""
    lb = label_item[0]
    lc = _center(lb)
    lh = max(np.ptp(np.array(lb)[:, 1]), 1)
    right = [it for it in items if it is not label_item
             and abs(_center(it[0])[1] - lc[1]) < lh
             and _center(it[0])[0] > lc[0]]
    if right:
        right.sort(key=lambda it: _center(it[0])[0])
        return " ".join(i[1] for i in right), float(np.mean([i[2] for i in right]))
    below = [it for it in items if _center(it[0])[1] > lc[1] + lh * 0.5
             and abs(_center(it[0])[0] - lc[0]) < 250]
    if below:
        below.sort(key=lambda it: _center(it[0])[1])
        return below[0][1], float(below[0][2])
    return None, 0.0


def _find_value(key, results):
    """Look for the label, then the value beside/below it."""
    for item in results:
        low = item[1].lower()
        if any(kw in low for kw in LABELS[key]):
            # value may be inside the same box: "Name: JOHN DOE"
            parts = re.split(r"[:\-]", item[1], maxsplit=1)
            if len(parts) == 2 and len(parts[1].strip()) > 2:
                return parts[1].strip(), float(item[2])
            v, c = _value_near_label(item, results)
            if v:
                return v, c
    return None, 0.0


def extract_fields(results) -> dict:
    """Extract the four card fields with per-field confidence."""
    fields, conf = {}, {}

    for key in FIELD_KEYS:
        v, c = _find_value(key, results)
        if v is None:
            continue
        if key in ("date_of_birth", "expiry_date"):
            v = _clean_date(v)
        elif key == "licence_number":
            v = _clean_licence(v)
        elif key == "name":
            v = _clean_name(v)
        if v:
            fields[key], conf[key] = v, c

    # Fallback for dates: if labels failed, take dates in reading order.
    # The earlier date is the date of birth, the later one the expiry date.
    if "date_of_birth" not in fields or "expiry_date" not in fields:
        all_dates = []
        for r in sorted(results, key=lambda r: (_center(r[0])[1], _center(r[0])[0])):
            d = _clean_date(r[1])
            if d:
                all_dates.append((d, float(r[2])))
        if len(all_dates) >= 2:
            fields.setdefault("date_of_birth", all_dates[0][0])
            conf.setdefault("date_of_birth", all_dates[0][1])
            fields.setdefault("expiry_date", all_dates[-1][0])
            conf.setdefault("expiry_date", all_dates[-1][1])

    return {"fields": fields, "confidence": conf,
            "raw_text": [r[1] for r in results]}