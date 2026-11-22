"""End-to-end pipeline: image -> detected card (A), rectified (B), OCR (C)."""
import argparse
import json
import logging
from pathlib import Path
import cv2
from .detect import find_card_contour, draw_corners
from .rectify import rectify
from .preprocess import preprocess_for_ocr
from .ocr import auto_rotate, extract_fields

log = logging.getLogger(__name__)


def process_image(path: str, steps=("gray", "denoise", "clahe")) -> dict:
    img = cv2.imread(path)
    if img is None:
        raise FileNotFoundError(path)

    corners = find_card_contour(img)
    if corners is None:
        return {"success": False, "error": "card_not_found", "image": img}

    detected = draw_corners(img, corners)         # Output A
    rectified = rectify(img, corners)             # Output B
    prepped = preprocess_for_ocr(rectified, steps)
    oriented, results = auto_rotate(prepped)
    ocr_out = extract_fields(results)             # Output C

    return {"success": True, "corners": corners.tolist(),
            "detected": detected, "rectified": rectified,
            "preprocessed": oriented, "ocr": ocr_out}


def show(res: dict):
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(1, 3, figsize=(16, 5))
    ax[0].imshow(cv2.cvtColor(res["detected"], cv2.COLOR_BGR2RGB))
    ax[0].set_title("A: Detected")
    ax[1].imshow(cv2.cvtColor(res["rectified"], cv2.COLOR_BGR2RGB))
    ax[1].set_title("B: Rectified")
    ax[2].imshow(res["preprocessed"], cmap="gray")
    ax[2].set_title("Preprocessed")
    for a in ax:
        a.axis("off")
    plt.tight_layout()
    plt.show()


def main():
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    p = argparse.ArgumentParser()
    p.add_argument("--image", required=True)
    p.add_argument("--out", default="outputs")
    p.add_argument("--show", action="store_true")
    a = p.parse_args()

    res = process_image(a.image)
    if not res["success"]:
        print(json.dumps({"success": False, "error": res["error"]}, indent=2))
        return

    out = Path(a.out)
    out.mkdir(exist_ok=True)
    stem = Path(a.image).stem
    cv2.imwrite(str(out / f"{stem}_A_detected.jpg"), res["detected"])
    cv2.imwrite(str(out / f"{stem}_B_rectified.jpg"), res["rectified"])
    (out / f"{stem}_C_ocr.json").write_text(json.dumps(res["ocr"], indent=2))
    print(json.dumps(res["ocr"], indent=2))
    if a.show:
        show(res)


if __name__ == "__main__":
    main()