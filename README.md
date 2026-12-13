# Driver Drowsiness Alert System (MediaPipe)

Real-time driver drowsiness, yawn, and head-nod detection system using Python, OpenCV, and MediaPipe Face Landmarker.

## Features

- **Eye Closure Detection (EAR):** Calculates Eye Aspect Ratio from MediaPipe facial landmarks and triggers an alert when eyes stay closed past `--closed-seconds`.
- **Head Nod Detection:** Uses MediaPipe's facial transformation matrix (`cv2.RQDecomp3x3`) to estimate head pitch and detect sustained forward/backward nodding.
- **Yawn Detection (MAR):** Calculates Mouth Aspect Ratio with duration filtering (`--yawn-seconds`) to avoid false triggers from talking.
- **Alert Priority:** Drowsiness alerts (eye closure or head nod) take priority over yawn warnings.
- **Non-Blocking Audio Alerts:** Plays beeps in a background thread with a configurable `--cooldown` interval so the video feed stays smooth.
- **CSV Event Logging:** Records drowsiness and yawn events with timestamps, EAR, MAR, pitch angle, and duration to `drowsiness_log.csv`.
- **Headless Mode:** Run without a GUI window using `--headless`.

## Requirements

- Python 3.9+
- `opencv-python`
- `mediapipe`
- `numpy`
- MediaPipe `face_landmarker.task` model file in the project root (or specified via `--model`)

## Setup

```powershell
python -m venv venv
.\venv\Scripts\activate
pip install opencv-python mediapipe numpy
```

## Usage

Run with default settings:

```powershell
.\venv\Scripts\python.exe main.py
```

Press `q` in the video window to quit.

### CLI Options

| Flag | Default | Description |
| :--- | :--- | :--- |
| `--ear-threshold` | `0.22` | EAR below this value is treated as eyes closed |
| `--mar-threshold` | `0.60` | MAR above this value is treated as yawning |
| `--closed-seconds` | `1.5` | Seconds eyes must stay closed to trigger alarm |
| `--yawn-seconds` | `1.0` | Seconds yawning must last to trigger warning |
| `--pitch-threshold` | `15.0` | Head pitch angle (degrees) for nod detection |
| `--nod-seconds` | `1.5` | Seconds head nod must last to trigger alarm |
| `--cooldown` | `2.0` | Minimum seconds between audio beeps |
| `--camera` | `0` | Camera device index |
| `--model` | `face_landmarker.task` | Path to MediaPipe FaceLandmarker `.task` file |
| `--log-file` | `drowsiness_log.csv` | CSV file path for alert event logs |
| `--headless` | `False` | Run without displaying the video window |

### Examples

Faster beep interval (0.5s) and stricter eye-closure limit (1.0s):

```powershell
.\venv\Scripts\python.exe main.py --cooldown 0.5 --closed-seconds 1.0
```

Run in headless mode with a custom log file:

```powershell
.\venv\Scripts\python.exe main.py --headless --log-file logs/session.csv
```

## CSV Log Format

Events are logged when an alert state begins:

```csv
timestamp,event,ear,mar,pitch_deg,duration_s
2026-12-13 17:30:05,DROWSINESS_EYES,0.184,0.312,4.2,1.52
2026-12-13 17:30:22,YAWN,0.265,0.680,2.1,1.04
```
