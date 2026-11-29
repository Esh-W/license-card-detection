"""OCR wrapper, auto-rotation and field extraction."""
import logging
import re
from datetime import date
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


# --- Field extraction (Sri Lankan licence: numbered field codes) --------------
import logging
log = logging.getLogger(__name__)

# Code printed on the card -> field.
CODE_MAP = {
    "licence_number": ["5"],
    "name":           ["1,2"],
    "date_of_birth":  ["3"],
    "expiry_date":    ["4b"],
}

DATE_RE = r"(\d{2})\s*[\s./\-]\s*(\d{2})\s*[\s./\-]\s*(\d{4})"
LICENCE_RE = r"^[A-Z]\d{6,8}$"      # e.g. B2534328
LOOKAHEAD = 4                        # how many tokens after the code to inspect


def _norm_code(text: str) -> str:
    """'1, 2' / '1.2' / ' 4A ' -> canonical code string."""
    t = text.strip().lower().replace(" ", "").replace(".", ",")
    return t


def _find_code(tokens, codes):
    """Index of the first token that is exactly one of the codes."""
    for i, t in enumerate(tokens):
        if _norm_code(t) in codes:
            return i
    return None


def _date_in(text: str):
    m = re.search(DATE_RE, text)
    if m:
        day, month, year = m.groups()
    else:
        digits = text.strip()
        if not re.fullmatch(r"\d{8}", digits):
            return None
        day, month, year = digits[:2], digits[2:4], digits[4:]

    try:
        date(int(year), int(month), int(day))
    except ValueError:
        return None
    return f"{day}/{month}/{year}"


def _after(tokens, confs, idx, accept):
    """First of the next LOOKAHEAD tokens that `accept` turns into a value."""
    codes = {code for field_codes in CODE_MAP.values() for code in field_codes}
    for j in range(idx + 1, min(idx + 1 + LOOKAHEAD, len(tokens))):
        if _norm_code(tokens[j]) in codes:
            break
        val = accept(tokens[j])
        if val:
            return val, confs[j]
    return None, 0.0


def _licence(text: str):
    t = re.sub(r"[^A-Za-z0-9]", "", text).upper()
    return t if re.match(LICENCE_RE, t) else None


def _name_after(tokens, confs, idx):
    """Name spans up to 2 lines (surname line, given-names line); stop at digits."""
    parts, cs = [], []
    for j in range(idx + 1, min(idx + 1 + 3, len(tokens))):
        t = tokens[j].strip()
        if re.search(r"\d", t) or len(t) < 3:
            break
        parts.append(t.upper())
        cs.append(confs[j])
        if len(parts) == 2:
            break
    return (" ".join(parts), float(np.mean(cs))) if parts else (None, 0.0)


def _date_from_region(bbox, image: np.ndarray):
    points = np.asarray(bbox, dtype=np.float32)
    height, width = image.shape[:2]
    x0 = max(0, int(points[:, 0].min() - 0.02 * width))
    x1 = min(width, int(points[:, 0].max() + 0.36 * width))
    y0 = max(0, int(points[:, 1].min() - 0.04 * height))
    y1 = min(height, int(points[:, 1].max() + 0.08 * height))
    crop = image[y0:y1, x0:x1]
    if crop.size == 0:
        return None, 0.0

    if crop.ndim == 3:
        crop = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
    crop = cv2.resize(crop, None, fx=3, fy=3, interpolation=cv2.INTER_CUBIC)
    crop = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(crop)

    candidates = [
        (_date_in(text), float(confidence))
        for _, text, confidence in run_ocr(crop)
    ]
    candidates = [(value, confidence) for value, confidence in candidates if value]
    return max(candidates, key=lambda item: item[1]) if candidates else (None, 0.0)


def extract_fields(results, image: np.ndarray | None = None) -> dict:
    """Extract the 4 fields using the numbered codes printed on the card."""
    tokens = [r[1] for r in results]
    confs = [float(r[2]) for r in results]
    fields, conf = {}, {}

    for key, codes in CODE_MAP.items():
        idx = _find_code(tokens, codes)
        if idx is None:
            log.warning("code %s not found for %s", codes, key)
            continue
        if key == "licence_number":
            v, c = _after(tokens, confs, idx, _licence)
        elif key == "name":
            v, c = _name_after(tokens, confs, idx)
        else:
            v, c = _after(tokens, confs, idx, _date_in)
            if not v and image is not None:
                v, c = _date_from_region(results[idx][0], image)
        if v:
            fields[key], conf[key] = v, c
        else:
            log.warning("no value found after code for %s", key)

    # Sanity checks: warn rather than silently return nonsense
    dob, exp = fields.get("date_of_birth"), fields.get("expiry_date")
    if dob and int(dob[-4:]) > 2010:
        log.warning("DOB year %s looks wrong: is code 3 mapped to date of birth?", dob[-4:])
    if dob and exp and int(exp[-4:]) <= int(dob[-4:]):
        log.warning("expiry %s is not after DOB %s", exp, dob)

    return {"fields": fields, "confidence": conf, "raw_text": tokens}