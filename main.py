import time
import platform
import cv2
import numpy as np
import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision

# --- THRESHOLDS (Tune these for your face & camera distance) ---
EAR_THRESHOLD = 0.22       # Below this = eyes considered closed
MAR_THRESHOLD = 0.60       # Above this = yawning
CLOSED_SECONDS_LIMIT = 1.5 # Seconds eyes must stay closed to trigger alarm

# MediaPipe 468 landmark indices for eyes and mouth
LEFT_EYE = [362, 385, 387, 263, 373, 380]
RIGHT_EYE = [33, 160, 158, 133, 153, 144]
MOUTH = [78, 13, 308, 14]  # Left corner, upper inner lip, right corner, lower inner lip

def trigger_beep():
    """Cross-platform simple audio alert without extra audio dependencies."""
    if platform.system() == "Windows":
        import winsound
        winsound.Beep(1000, 300)
    else:
        print("\a", end="", flush=True)

def get_point(landmarks, idx, width, height):
    lm = landmarks[idx]
    return np.array([lm.x * width, lm.y * height])

def calculate_ear(landmarks, eye_indices, w, h):
    pts = [get_point(landmarks, i, w, h) for i in eye_indices]
    # Vertical distances
    v1 = np.linalg.norm(pts[1] - pts[5])
    v2 = np.linalg.norm(pts[2] - pts[4])
    # Horizontal distance
    horiz = np.linalg.norm(pts[0] - pts[3])
    return (v1 + v2) / (2.0 * horiz)

def calculate_mar(landmarks, mouth_indices, w, h):
    left, top, right, bottom = [get_point(landmarks, i, w, h) for i in mouth_indices]
    vertical = np.linalg.norm(top - bottom)
    horizontal = np.linalg.norm(left - right)
    return vertical / horizontal

# Initialize MediaPipe Face Landmarker
base_options = python.BaseOptions(model_asset_path="face_landmarker.task")
options = vision.FaceLandmarkerOptions(
    base_options=base_options,
    num_faces=1,
    min_face_detection_confidence=0.5,
    min_tracking_confidence=0.5
)
detector = vision.FaceLandmarker.create_from_options(options)

cap = cv2.VideoCapture(0)
eye_closed_start = None

while cap.isOpened():
    ret, frame = cap.read()
    if not ret:
        break

    frame = cv2.flip(frame, 1)  # Mirror view
    h, w, _ = frame.shape
    rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_frame)

    result = detector.detect(mp_image)
    status_text = "ALERT: AWAKE"
    color = (0, 255, 0)

    if result.face_landmarks:
        landmarks = result.face_landmarks[0]

        left_ear = calculate_ear(landmarks, LEFT_EYE, w, h)
        right_ear = calculate_ear(landmarks, RIGHT_EYE, w, h)
        avg_ear = (left_ear + right_ear) / 2.0
        mar = calculate_mar(landmarks, MOUTH, w, h)

        # Draw eye & mouth points for visual feedback
        for idx in LEFT_EYE + RIGHT_EYE + MOUTH:
            pt = tuple(get_point(landmarks, idx, w, h).astype(int))
            cv2.circle(frame, pt, 2, (255, 255, 0), -1)

        # Rolling time-window check for eye closure
        if avg_ear < EAR_THRESHOLD:
            if eye_closed_start is None:
                eye_closed_start = time.time()
            elapsed = time.time() - eye_closed_start

            if elapsed >= CLOSED_SECONDS_LIMIT:
                status_text = f"DROWSINESS ALERT! ({elapsed:.1f}s)"
                color = (0, 0, 255)
                trigger_beep()
        else:
            eye_closed_start = None

        # Yawn check
        if mar > MAR_THRESHOLD:
            status_text = "YAWN DETECTED - TAKE A BREAK!"
            color = (0, 165, 255)

        cv2.putText(frame, f"EAR: {avg_ear:.2f} | MAR: {mar:.2f}", (20, 40),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)

    cv2.putText(frame, status_text, (20, 80),
                cv2.FONT_HERSHEY_SIMPLEX, 0.9, color, 3)
    cv2.imshow("Driver Drowsiness Alert System", frame)

    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

cap.release()
cv2.destroyAllWindows()