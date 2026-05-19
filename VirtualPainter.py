import cv2
import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision
import numpy as np
import urllib.request
import os

# 1. Automatically download the required AI model file
model_path = 'hand_landmarker.task'
if not os.path.exists(model_path):
    print("Downloading AI Model... please wait.")
    url = "https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task"
    urllib.request.urlretrieve(url, model_path)
    print("Download complete!")

# 2. Setup the modern MediaPipe Tasks API
base_options = python.BaseOptions(model_asset_path=model_path)
options = vision.HandLandmarkerOptions(base_options=base_options, num_hands=1)
detector = vision.HandLandmarker.create_from_options(options)

# 3. Initialize webcam
cap = cv2.VideoCapture(0)

# 4. Initialize canvas and variables dynamically based on webcam resolution
ret, frame = cap.read()
if not ret:
    print("Failed to grab camera feed.")
    exit()
h, w, _ = frame.shape
canvas = np.zeros((h, w, 3), dtype=np.uint8)
prev_x, prev_y = None, None

print("Running Virtual Painter! Press 'q' to quit.")

while True:
    ret, frame = cap.read()
    if not ret:
        break

    # Flip horizontally for a natural mirror effect
    frame = cv2.flip(frame, 1)
    
    # Convert to RGB and feed to MediaPipe
    rgb_image = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_image)

    # Detect hands
    detection_result = detector.detect(mp_image)

    # 5. Process the results
    if detection_result.hand_landmarks:
        for hand_landmarks in detection_result.hand_landmarks:
            # Landmark 0 is Wrist, Landmark 8 is Index Finger Tip
            wrist = hand_landmarks[0]
            index_finger = hand_landmarks[8]
            
            wrist_x, wrist_y = int(wrist.x * w), int(wrist.y * h)
            finger_x, finger_y = int(index_finger.x * w), int(index_finger.y * h)

            # Visual feedback: draw a glowing blue circle on the finger
            cv2.circle(frame, (finger_x, finger_y), 10, (255, 0, 0), cv2.FILLED)

            # Distance calculation to act as a "brush click"
            distance = np.sqrt((finger_x - wrist_x) ** 2 + (finger_y - wrist_y) ** 2)

            # If finger is extended (distance > 40) and not resting at the bottom of the screen
            if distance > 40 and finger_y < (h - 80): 
                if prev_x is not None and prev_y is not None:
                    # Draw red line
                    cv2.line(canvas, (prev_x, prev_y), (finger_x, finger_y), (0, 0, 255), 7)
                prev_x, prev_y = finger_x, finger_y
            else:
                prev_x, prev_y = None, None

    # 6. Overlay the canvas
    alpha = 0.5
    cv2.addWeighted(canvas, alpha, frame, 1 - alpha, 0, frame)

    cv2.imshow('Virtual Painter', frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
