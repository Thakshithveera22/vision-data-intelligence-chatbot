from pathlib import Path

import cv2
import numpy as np

out = Path("uploads/sample_scene.jpg")
out.parent.mkdir(exist_ok=True)
img = np.zeros((480, 720, 3), dtype=np.uint8) + 245
cv2.rectangle(img, (80, 220), (220, 390), (40, 120, 220), -1)
cv2.rectangle(img, (390, 180), (610, 380), (50, 180, 90), -1)
cv2.circle(img, (320, 270), 55, (220, 80, 60), -1)
cv2.putText(img, "sample visual analytics scene", (70, 70), cv2.FONT_HERSHEY_SIMPLEX, 1, (30, 30, 30), 2)
cv2.imwrite(str(out), img)
print(out)
