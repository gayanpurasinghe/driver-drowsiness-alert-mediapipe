import argparse
import csv
import os
import platform
import threading
import time
import cv2
import numpy as np
import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision

# MediaPipe 468 landmark indices for eyes and mouth
LEFT_EYE = [362, 385, 387, 263, 373, 380]
RIGHT_EYE = [33, 160, 158, 133, 153, 144]
MOUTH = [78, 13, 308, 14]  # Left corner, upper inner lip, right corner, lower inner lip


def parse_args():
    parser = argparse.ArgumentParser(description="Driver Drowsiness Alert System")
    parser.add_argument("--ear-threshold", type=float, default=0.22, help="EAR below this = eyes closed")
    parser.add_argument("--mar-threshold", type=float, default=0.60, help="MAR above this = yawning")
    parser.add_argument("--closed-seconds", type=float, default=1.5, help="Seconds eyes closed to trigger alarm")
    parser.add_argument("--yawn-seconds", type=float, default=1.0, help="Seconds yawning to trigger warning")
    parser.add_argument("--pitch-threshold", type=float, default=15.0, help="Head pitch (deg) for nod detection")
    parser.add_argument("--nod-seconds", type=float, default=1.5, help="Seconds head nodded to trigger alarm")
    parser.add_argument("--cooldown", type=float, default=0.25, help="Minimum seconds between audio beeps")
    parser.add_argument("--camera", type=int, default=0, help="Camera device index")
    parser.add_argument("--model", type=str, default="face_landmarker.task", help="Path to FaceLandmarker model")
    parser.add_argument("--log-file", type=str, default="drowsiness_log.csv", help="CSV file for alert event logs")
    parser.add_argument("--headless", action="store_true", help="Run without displaying the video window")
    return parser.parse_args()


def _play_beep():
    """Play a single platform-appropriate beep."""
    if platform.system() == "Windows":
        import winsound
        winsound.Beep(1000, 300)
    else:
        print("\a", end="", flush=True)


class AudioAlert:
    """Non-blocking audio alert with cooldown."""

    def __init__(self, cooldown_seconds: float):
        self.cooldown_seconds = cooldown_seconds
        self._last_beep = 0.0

    def trigger(self):
        now = time.time()
        if now - self._last_beep >= self.cooldown_seconds:
            self._last_beep = now
            threading.Thread(target=_play_beep, daemon=True).start()


def log_event(log_path: str, event: str, ear: float, mar: float, pitch: float, duration: float):
    """Append a drowsiness or yawn event to the CSV log."""
    file_exists = os.path.isfile(log_path)
    with open(log_path, "a", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        if not file_exists:
            writer.writerow(["timestamp", "event", "ear", "mar", "pitch_deg", "duration_s"])
        writer.writerow([
            time.strftime("%Y-%m-%d %H:%M:%S"),
            event,
            f"{ear:.3f}",
            f"{mar:.3f}",
            f"{pitch:.1f}",
            f"{duration:.2f}",
        ])


def get_point(landmarks, idx, width, height):
    lm = landmarks[idx]
    return np.array([lm.x * width, lm.y * height])


def calculate_ear(landmarks, eye_indices, w, h):
    pts = [get_point(landmarks, i, w, h) for i in eye_indices]
    v1 = np.linalg.norm(pts[1] - pts[5])
    v2 = np.linalg.norm(pts[2] - pts[4])
    horiz = np.linalg.norm(pts[0] - pts[3])
    if horiz == 0:
        return 0.0
    return (v1 + v2) / (2.0 * horiz)


def calculate_mar(landmarks, mouth_indices, w, h):
    left, top, right, bottom = [get_point(landmarks, i, w, h) for i in mouth_indices]
    vertical = np.linalg.norm(top - bottom)
    horizontal = np.linalg.norm(left - right)
    if horizontal == 0:
        return 0.0
    return vertical / horizontal


def get_head_pitch(result) -> float:
    """Extract head pitch angle in degrees from MediaPipe's facial transformation matrix."""
    if not result.facial_transformation_matrixes:
        return 0.0
    matrix = np.array(result.facial_transformation_matrixes[0], dtype=np.float64).reshape(4, 4)
    angles, _, _, _, _, _ = cv2.RQDecomp3x3(matrix[:3, :3])
    return float(angles[0])


def main():
    args = parse_args()

    if not os.path.isfile(args.model):
        raise FileNotFoundError(f"Model file not found: {args.model}")

    base_options = python.BaseOptions(model_asset_path=args.model)
    options = vision.FaceLandmarkerOptions(
        base_options=base_options,
        num_faces=1,
        min_face_detection_confidence=0.5,
        min_tracking_confidence=0.5,
        output_facial_transformation_matrixes=True,
    )
    detector = vision.FaceLandmarker.create_from_options(options)

    cap = cv2.VideoCapture(args.camera)
    if not cap.isOpened():
        raise RuntimeError(f"Could not open camera index {args.camera}")

    audio = AudioAlert(args.cooldown)
    eye_closed_start = None
    yawn_start = None
    nod_start = None
    last_logged_state = "AWAKE"

    try:
        while cap.isOpened():
            ret, frame = cap.read()
            if not ret:
                break

            frame = cv2.flip(frame, 1)
            h, w, _ = frame.shape
            rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_frame)

            result = detector.detect(mp_image)
            status_text = "ALERT: AWAKE"
            color = (0, 255, 0)
            current_state = "AWAKE"

            if result.face_landmarks:
                landmarks = result.face_landmarks[0]

                left_ear = calculate_ear(landmarks, LEFT_EYE, w, h)
                right_ear = calculate_ear(landmarks, RIGHT_EYE, w, h)
                avg_ear = (left_ear + right_ear) / 2.0
                mar = calculate_mar(landmarks, MOUTH, w, h)
                pitch = get_head_pitch(result)

                if not args.headless:
                    for idx in LEFT_EYE + RIGHT_EYE + MOUTH:
                        pt = tuple(get_point(landmarks, idx, w, h).astype(int))
                        cv2.circle(frame, pt, 2, (255, 255, 0), -1)

                now = time.time()

                # Eye closure duration
                eye_elapsed = 0.0
                if avg_ear < args.ear_threshold:
                    if eye_closed_start is None:
                        eye_closed_start = now
                    eye_elapsed = now - eye_closed_start
                else:
                    eye_closed_start = None

                # Head nod duration
                nod_elapsed = 0.0
                if abs(pitch) > args.pitch_threshold:
                    if nod_start is None:
                        nod_start = now
                    nod_elapsed = now - nod_start
                else:
                    nod_start = None

                # Yawn duration
                yawn_elapsed = 0.0
                if mar > args.mar_threshold:
                    if yawn_start is None:
                        yawn_start = now
                    yawn_elapsed = now - yawn_start
                else:
                    yawn_start = None

                # Alert priority: Drowsiness (eyes or nod) > Yawn > Awake
                if eye_elapsed >= args.closed_seconds:
                    status_text = f"DROWSINESS ALERT! (Eyes {eye_elapsed:.1f}s)"
                    color = (0, 0, 255)
                    current_state = "DROWSINESS_EYES"
                    audio.trigger()
                    if last_logged_state != current_state:
                        log_event(args.log_file, current_state, avg_ear, mar, pitch, eye_elapsed)
                elif nod_elapsed >= args.nod_seconds:
                    status_text = f"DROWSINESS ALERT! (Head Nod {nod_elapsed:.1f}s)"
                    color = (0, 0, 255)
                    current_state = "DROWSINESS_NOD"
                    audio.trigger()
                    if last_logged_state != current_state:
                        log_event(args.log_file, current_state, avg_ear, mar, pitch, nod_elapsed)
                elif yawn_elapsed >= args.yawn_seconds:
                    status_text = f"YAWN DETECTED - TAKE A BREAK! ({yawn_elapsed:.1f}s)"
                    color = (0, 165, 255)
                    current_state = "YAWN"
                    if last_logged_state != current_state:
                        log_event(args.log_file, current_state, avg_ear, mar, pitch, yawn_elapsed)

                last_logged_state = current_state

                if not args.headless:
                    cv2.putText(
                        frame,
                        f"EAR: {avg_ear:.2f} | MAR: {mar:.2f} | Pitch: {pitch:.1f} deg",
                        (20, 40),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.65,
                        (255, 255, 255),
                        2,
                    )

            if not args.headless:
                cv2.putText(frame, status_text, (20, 80), cv2.FONT_HERSHEY_SIMPLEX, 0.9, color, 3)
                cv2.imshow("Driver Drowsiness Alert System", frame)
                if cv2.waitKey(1) & 0xFF == ord("q"):
                    break
    finally:
        cap.release()
        if not args.headless:
            cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
