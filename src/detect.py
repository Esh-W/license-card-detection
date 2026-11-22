"""Licence card detection and corner extraction (classical CV)."""
import logging
import cv2
import numpy as np
from .rectify import order_corners

log = logging.getLogger(__name__)

CARD_ASPECT = 85.6 / 53.98        # ~1.586
MIN_AREA, MAX_AREA = 0.04, 0.92   # fraction of image area
ASPECT_TOL = 0.30                 # allowed relative deviation (perspective!)


def _to_quad(contour: np.ndarray) -> np.ndarray:
    """Reduce a contour to 4 points: polygon approx, else min-area rectangle."""
    hull = cv2.convexHull(contour)
    peri = cv2.arcLength(hull, True)
    for eps in (0.02, 0.03, 0.04, 0.05, 0.06):
        approx = cv2.approxPolyDP(hull, eps * peri, True)
        if len(approx) == 4:
            return approx.reshape(4, 2).astype(np.float32)
    return cv2.boxPoints(cv2.minAreaRect(hull)).astype(np.float32)


def _aspect(quad: np.ndarray) -> float:
    q = order_corners(quad)
    w = (np.linalg.norm(q[1] - q[0]) + np.linalg.norm(q[2] - q[3])) / 2
    h = (np.linalg.norm(q[3] - q[0]) + np.linalg.norm(q[2] - q[1])) / 2
    long_, short = max(w, h), max(min(w, h), 1e-6)
    return long_ / short


def _masks(gray: np.ndarray):
    """Yield (name, binary mask) candidates from different strategies."""
    blur = cv2.GaussianBlur(gray, (5, 5), 0)

    # 1. Canny with thresholds from the median brightness
    med = np.median(blur)
    edges = cv2.Canny(blur, int(max(0, 0.66 * med)), int(min(255, 1.33 * med)))
    k = cv2.getStructuringElement(cv2.MORPH_RECT, (5, 5))
    edges = cv2.morphologyEx(edges, cv2.MORPH_CLOSE, k, iterations=2)
    yield "canny", edges

    # 2. Otsu threshold (both polarities: light or dark card)
    _, otsu = cv2.threshold(blur, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    for name, m in (("otsu", otsu), ("otsu_inv", cv2.bitwise_not(otsu))):
        yield name, cv2.morphologyEx(m, cv2.MORPH_CLOSE, k, iterations=2)

    # 3. Adaptive threshold (uneven lighting / shadows)
    ad = cv2.adaptiveThreshold(blur, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                               cv2.THRESH_BINARY_INV, 31, 5)
    yield "adaptive", cv2.morphologyEx(ad, cv2.MORPH_CLOSE, k, iterations=3)


def find_card_contour(img: np.ndarray, max_dim: int = 800, debug: dict | None = None):
    """Return the 4 ordered card corners in ORIGINAL image coordinates, or None.

    If `debug` is a dict, intermediate masks are stored in it.
    """
    scale = min(1.0, max_dim / max(img.shape[:2]))
    small = cv2.resize(img, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
    img_area = gray.shape[0] * gray.shape[1]

    best, best_score, best_name = None, 0.0, ""
    for name, mask in _masks(gray):
        if debug is not None:
            debug[name] = mask
        cnts, _ = cv2.findContours(mask, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
        for c in sorted(cnts, key=cv2.contourArea, reverse=True)[:8]:
            area_ratio = cv2.contourArea(c) / img_area
            if not (MIN_AREA <= area_ratio <= MAX_AREA):
                continue
            quad = _to_quad(c)
            aspect_err = abs(_aspect(quad) - CARD_ASPECT) / CARD_ASPECT
            if aspect_err > ASPECT_TOL:
                continue
            # Prefer large, card-shaped, rectangular candidates
            rectangularity = cv2.contourArea(c) / max(cv2.contourArea(quad), 1)
            score = area_ratio * (1 - aspect_err) * min(rectangularity, 1.0)
            if score > best_score:
                best, best_score, best_name = quad, score, name

    if best is None:
        log.warning("No card found")
        return None
    log.info("Card found via %s (score %.3f)", best_name, best_score)
    return order_corners(best / scale)


def draw_corners(img: np.ndarray, corners: np.ndarray) -> np.ndarray:
    """Output A: card outline with labelled corners."""
    out = img.copy()
    th = max(2, img.shape[1] // 300)
    cv2.polylines(out, [corners.astype(np.int32)], True, (0, 255, 0), th)
    for i, (x, y) in enumerate(corners):
        cv2.circle(out, (int(x), int(y)), th * 4, (0, 0, 255), -1)
        cv2.putText(out, ["TL", "TR", "BR", "BL"][i], (int(x) + 10, int(y) - 10),
                    cv2.FONT_HERSHEY_SIMPLEX, th / 2, (255, 0, 0), th)
    return out