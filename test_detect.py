import sys
import cv2
import matplotlib.pyplot as plt
from src.detect import find_card_contour, draw_corners
from src.rectify import rectify

path = sys.argv[1]
img = cv2.imread(path)
assert img is not None, f"Could not read {path}"

dbg = {}
corners = find_card_contour(img, debug=dbg)

fig, ax = plt.subplots(1, 3, figsize=(15, 5))
if corners is None:
    ax[0].imshow(cv2.cvtColor(img, cv2.COLOR_BGR2RGB)); ax[0].set_title("NOT FOUND")
else:
    ax[0].imshow(cv2.cvtColor(draw_corners(img, corners), cv2.COLOR_BGR2RGB))
    ax[0].set_title("A: detected card")
    ax[1].imshow(cv2.cvtColor(rectify(img, corners), cv2.COLOR_BGR2RGB))
    ax[1].set_title("B: rectified")
ax[2].imshow(dbg.get("canny"), cmap="gray"); ax[2].set_title("Canny mask")
for a in ax: a.axis("off")
plt.tight_layout(); plt.show()