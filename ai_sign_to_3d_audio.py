# Echo Vision - AI Sign-to-3D Audio Map for Blind
# Requirements: ultralytics, opencv-python, numpy, sounddevice, scipy

import cv2
import numpy as np
from ultralytics import YOLO
import sounddevice as sd
from scipy.signal import chirp

# Initialize YOLOv8 model
model = YOLO("yolov8n.pt")  # yolov8n = lightweight version for real-time

# Audio parameters
fs = 44100  # sampling frequency
duration = 0.3  # seconds per beep

def play_sound(pan=0.0):
    """
    Play a beep sound with stereo panning
    pan: -1.0 (left) to 1.0 (right)
    """
    t = np.linspace(0, duration, int(fs*duration))
    beep = 0.3 * np.sin(2*np.pi*500*t)  # simple sine wave beep

    # Create stereo signal
    left = beep * (1 - pan)/2
    right = beep * (1 + pan)/2
    stereo = np.vstack((left, right)).T

    sd.play(stereo, fs, blocking=False)

# Start webcam
cap = cv2.VideoCapture(0)

while True:
    ret, frame = cap.read()
    if not ret:
        break

    results = model(frame)[0]  # Run YOLOv8 detection

    for r in results.boxes:
        x1, y1, x2, y2 = map(int, r.xyxy[0])
        conf = float(r.conf[0])
        cls = int(r.cls[0])

        # Draw bounding box
        cv2.rectangle(frame, (x1,y1), (x2,y2), (0,255,0), 2)
        cv2.putText(frame, f'{cls}:{conf:.2f}', (x1, y1-10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0,255,0), 1)

        # Approximate object position for 3D audio
        # x_center: left(-1) to right(1)
        x_center = (x1 + x2)/2
        pan = (x_center / frame.shape[1]) * 2 - 1

        # Distance estimate using bbox height
        height = y2 - y1
        distance_factor = np.clip(1 - height/frame.shape[0], 0, 1)

        # Play beep (faster for closer objects)
        play_sound(pan=pan)

    cv2.imshow("Echo Vision", frame)
    if cv2.waitKey(1) & 0xFF == 27:  # ESC to exit
        break

cap.release()
cv2.destroyAllWindows()
