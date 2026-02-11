import cv2
import time

cap = cv2.VideoCapture(0)

prev = time.time()

while True:
    ret, frame = cap.read()
    if not ret:
        break

    now = time.time()
    fps = 1 / (now - prev)
    prev = now

    print(int(fps))

    cv2.imshow("cam", frame)
    if cv2.waitKey(1) == 27:
        break

cap.release()
cv2.destroyAllWindows()
