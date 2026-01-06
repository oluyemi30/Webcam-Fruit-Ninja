import cv2
import numpy as np

print("Creating test window...")
img = np.zeros((500, 500, 3), dtype=np.uint8)
cv2.putText(img, "Test Window - Press Q to close", (50, 250), 
            cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)

cv2.imshow("Test", img)
print("Window created. Press 'q' to close...")
cv2.waitKey(0)
cv2.destroyAllWindows()
print("Done!")
