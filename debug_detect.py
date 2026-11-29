import sys, cv2
import matplotlib.pyplot as plt
from src import detect

img = cv2.imread(sys.argv[1])
dbg = {}
corners = detect.find_card_contour(img, debug=dbg)

names = list(dbg)
fig, ax = plt.subplots(1, len(names) + 1, figsize=(4 * (len(names) + 1), 4))
for a, n in zip(ax[1:], names):
    a.imshow(dbg[n], cmap="gray"); a.set_title(n); a.axis("off")
out = img if corners is None else detect.draw_corners(img, corners)
ax[0].imshow(cv2.cvtColor(out, cv2.COLOR_BGR2RGB))
ax[0].set_title("NOT FOUND" if corners is None else "result"); ax[0].axis("off")
plt.tight_layout(); plt.show()