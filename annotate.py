"""Click the 4 card corners, then type the field values.

Usage:
    python annotate.py data\\val            # annotate every un-annotated image in a folder
    python annotate.py data\\val\\card5.jpg  # or specific files

Mouse: left-click = add corner.   Keys: u = undo, r = reset, Enter = confirm, Esc = skip image
"""
import json
import sys
from pathlib import Path

import cv2
import numpy as np

from src.rectify import order_corners

FIELDS = ["licence_number", "name", "date_of_birth", "expiry_date"]
IMG_EXT = {".jpg", ".jpeg", ".png", ".bmp"}
ANN_DIR = Path("data/annotations")
WIN = "Click the 4 card corners | u=undo r=reset Enter=confirm Esc=skip"


def click_corners(img):
    scale = min(1.0, 1000 / max(img.shape[:2]))          # fit the screen
    base = cv2.resize(img, None, fx=scale, fy=scale)
    pts = []

    def redraw():
        view = base.copy()
        for i, (x, y) in enumerate(pts):
            cv2.circle(view, (int(x * scale), int(y * scale)), 5, (0, 0, 255), -1)
            cv2.putText(view, str(i + 1), (int(x * scale) + 8, int(y * scale) - 8),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 0, 0), 2)
        if len(pts) == 4:
            poly = (np.array(pts) * scale).astype(np.int32)
            cv2.polylines(view, [order_corners(poly.astype(np.float32)).astype(np.int32)],
                          True, (0, 255, 0), 2)
        cv2.imshow(WIN, view)

    def on_click(event, x, y, flags, param):
        if event == cv2.EVENT_LBUTTONDOWN and len(pts) < 4:
            pts.append((x / scale, y / scale))
            redraw()

    cv2.namedWindow(WIN)
    cv2.setMouseCallback(WIN, on_click)
    redraw()
    while True:
        k = cv2.waitKey(30) & 0xFF
        if k == 27:                                       # Esc
            cv2.destroyAllWindows()
            return None
        if k == ord("u") and pts:
            pts.pop(); redraw()
        if k == ord("r"):
            pts.clear(); redraw()
        if k in (13, 10) and len(pts) == 4:               # Enter
            cv2.destroyAllWindows()
            return order_corners(np.array(pts, dtype=np.float32)).tolist()


def annotate(path: Path):
    out = ANN_DIR / f"{path.stem}.json"
    if out.exists():
        print(f"skip {path.name} (already annotated)")
        return
    img = cv2.imread(str(path))
    if img is None:
        print(f"cannot read {path}")
        return

    corners = click_corners(img)
    if corners is None:
        print(f"skipped {path.name}")
        return

    print(f"\n--- {path.name} ---  (type exactly what is printed; blank = not on this card)")
    fields = {}
    for f in FIELDS:
        v = input(f"{f}: ").strip()
        if v:
            fields[f] = v

    ANN_DIR.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({"corners": corners, "fields": fields}, indent=2))
    print(f"saved {out}")


def main():
    targets = []
    for arg in sys.argv[1:]:
        p = Path(arg)
        if p.is_dir():
            targets += sorted(x for x in p.iterdir() if x.suffix.lower() in IMG_EXT)
        else:
            targets.append(p)
    if not targets:
        print(__doc__)
        return
    for t in targets:
        annotate(t)


if __name__ == "__main__":
    main()