"""Corner ordering and perspective correction."""
import cv2
import numpy as np

CARD_SIZE = (1012, 638)  # width, height (ID-1 card, 85.6 x 54 mm at ~300 dpi)


def order_corners(pts: np.ndarray) -> np.ndarray:
    """Order 4 points as top-left, top-right, bottom-right, bottom-left."""
    pts = pts.reshape(4, 2).astype(np.float32)
    s = pts.sum(axis=1)
    d = np.diff(pts, axis=1).ravel()
    return np.array([pts[np.argmin(s)],   # TL
                     pts[np.argmin(d)],   # TR
                     pts[np.argmax(s)],   # BR
                     pts[np.argmax(d)]],  # BL
                    dtype=np.float32)


def rectify(img: np.ndarray, corners: np.ndarray, size=CARD_SIZE) -> np.ndarray:
    """Warp the card to a normalized frontal view of fixed size."""
    corners = order_corners(corners)
    w, h = size

    # If the card is lying portrait, its "top edge" is the short side: rotate
    top = np.linalg.norm(corners[1] - corners[0])
    side = np.linalg.norm(corners[3] - corners[0])
    if side > top:
        corners = np.roll(corners, -1, axis=0)

    dst = np.array([[0, 0], [w - 1, 0], [w - 1, h - 1], [0, h - 1]],
                   dtype=np.float32)
    M = cv2.getPerspectiveTransform(corners, dst)
    return cv2.warpPerspective(img, M, (w, h), flags=cv2.INTER_CUBIC)