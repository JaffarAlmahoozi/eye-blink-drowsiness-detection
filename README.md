# Eye-Blink & Drowsiness Detection

A real-time webcam drowsiness and blink detector built with Python, OpenCV, and MediaPipe Face Mesh. It tracks your eye landmarks, calculates the Eye Aspect Ratio (EAR), and plays an alert sound if your eyes stay closed long enough to look like a micro-sleep rather than a normal blink.

## Team
- Jaffar Almahoozi
- Mohamad Alghamdi
- Jasim Alfadhli

## How It Works
- **Face & Eye Tracking:** Uses MediaPipe Face Mesh (468 landmarks) to grab 6 key points around each eye.
- **Eye Aspect Ratio (EAR):** Measures how open your eyes are using eyelid landmark distances. Open eyes sit around `0.28–0.34`, while closed eyes drop below `0.22`.
- **Blink vs. Drowsiness Filter:**
  - `1–2` closed frames: ignored as minor jitter.
  - `3–19` closed frames (`~100–600 ms`): counted as a normal blink when your eyes reopen.
  - `20+` closed frames (`~0.67 s` at 30 FPS): triggers a red on-screen warning and a non-blocking alarm sound.
- **CPU Friendly:** Runs at ~30 FPS on a regular CPU—no GPU needed.

## Setup

Make sure you have Python 3.10+ installed, then install the required packages:

```bash
pip install opencv-python mediapipe numpy scipy pygame matplotlib scikit-learn
```

## Running the Project

### Live Webcam Detection
```bash
python main.py
```
- Make sure `alarm.wav` is in the same folder so the audio alert works.
- Press `q` to close the window.

### Dataset Evaluation
```bash
python evaluate.py
```
- Runs validation on the Kaggle Driver Drowsiness Dataset (Open vs. Closed eyes) and outputs accuracy metrics along with EAR and confusion matrix plots.

## Limitations
- Strong glare on eyeglasses, sharp head turns, or very dim lighting can occasionally throw off landmark tracking.
