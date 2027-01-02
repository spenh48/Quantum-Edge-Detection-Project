import time
import cv2

# Index 0 is the default camera; change to 1 if you have a built-in laptop webcam
cap = cv2.VideoCapture(1, cv2.CAP_DSHOW)  # CAP_DSHOW = DirectShow, a fast Windows video driver

# 1. Switch to MJPG compression so frames transfer much faster over USB
cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))

# 2. Set a fast resolution (640x480 is ideal for real-time robot tracking)
cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

# 3. Request a higher frame rate (use 30 or 60 depending on your camera's spec)
cap.set(cv2.CAP_PROP_FPS, 60)

# Print what the camera actually accepted
print(
    f"Active settings: {int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))}x"
    f"{int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))} @ "
    f"{cap.get(cv2.CAP_PROP_FPS):.1f} FPS"
)

if not cap.isOpened():
    raise RuntimeError("Could not open camera. Try changing index 0 to 1.")

prev_time = time.time()

while True:
    ret, frame = cap.read()
    if not ret:
        break

    # Calculate live FPS (Frames Per Second)
    now = time.time()
    fps = 1.0 / max(now - prev_time, 1e-6)
    prev_time = now

    h, w = frame.shape[:2]
    # Draw a green crosshair at the center of the image
    cv2.drawMarker(frame, (w // 2, h // 2), (0, 255, 0), cv2.MARKER_CROSS, 20, 2)
    cv2.putText(
        frame,
        f"{w}x{h} | {fps:.1f} FPS",
        (10, 30),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.8,
        (0, 255, 0),
        2,
    )

    cv2.imshow("USB Camera Test (Press Q to quit)", frame)
    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

cap.release()
cv2.destroyAllWindows()