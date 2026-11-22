"""Preprocessing for OCR. Each step is separate so you can ablate it."""
import cv2
import numpy as np


def to_gray(img: np.ndarray) -> np.ndarray:
    return cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) if img.ndim == 3 else img


def denoise(gray: np.ndarray) -> np.ndarray:
    # Bilateral filter removes grain but keeps character edges sharp
    return cv2.bilateralFilter(gray, d=7, sigmaColor=50, sigmaSpace=50)


def enhance_contrast(gray: np.ndarray) -> np.ndarray:
    # CLAHE equalizes locally, so shadows and glare gradients are handled
    return cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(gray)


def sharpen(gray: np.ndarray) -> np.ndarray:
    blur = cv2.GaussianBlur(gray, (0, 0), 2)
    return cv2.addWeighted(gray, 1.5, blur, -0.5, 0)


def binarize(gray: np.ndarray) -> np.ndarray:
    # Adaptive threshold copes with uneven lighting
    return cv2.adaptiveThreshold(gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                                 cv2.THRESH_BINARY, 31, 15)


def preprocess_for_ocr(img: np.ndarray, steps=("gray", "denoise", "clahe")) -> np.ndarray:
    """Apply the chosen steps in order. Toggle `steps` to run ablations."""
    out = img
    if "gray" in steps:
        out = to_gray(out)
    if "denoise" in steps:
        out = denoise(out)
    if "clahe" in steps:
        out = enhance_contrast(out)
    if "sharpen" in steps:
        out = sharpen(out)
    if "binarize" in steps:
        out = binarize(out)
    return out