import time
import cv2
import mediapipe as mp
import numpy as np

# MediaPipe Face Mesh landmark indices for left and right eyes (6 points each)
LEFT_EYE = [362, 385, 387, 263, 373, 380]
RIGHT_EYE = [33, 160, 158, 133, 153, 144]

EAR_THRESHOLD = 0.22
CONSECUTIVE_FRAMES = 20
MIN_BLINK_FRAMES = 3


def euclidean_dist(p1, p2):
    return float(np.linalg.norm(np.array(p1, dtype=np.float32) - np.array(p2, dtype=np.float32)))


def compute_ear(eye_points):
    v1 = euclidean_dist(eye_points[1], eye_points[5])
    v2 = euclidean_dist(eye_points[2], eye_points[4])
    h = euclidean_dist(eye_points[0], eye_points[3])
    if h == 0.0:
        return 0.0
    return (v1 + v2) / (2.0 * h)


def trigger_alarm_beep():
    print("\a[ALERT] Drowsiness detected! Eyes closed too long.")


def main():
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        raise RuntimeError("Could not open webcam. Check camera permissions or index.")

    mp_face_mesh = mp.solutions.face_mesh
    closed_counter = 0
    blink_count = 0
    drowsy_events = 0
    was_drowsy = False
    ear_history = []
    prev_time = time.time()

    with mp_face_mesh.FaceMesh(
        max_num_faces=1,
        refine_landmarks=True,
        min_detection_confidence=0.5,
        min_tracking_confidence=0.5,
    ) as face_mesh:
        while True:
            ret, frame = cap.read()
            if not ret:
                break

            frame = cv2.flip(frame, 1)
            h, w, _ = frame.shape
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            results = face_mesh.process(rgb)

            ear_avg = None
            status_text = "STATUS: NO FACE"
            status_color = (200, 200, 200)

            if results.multi_face_landmarks:
                landmarks = results.multi_face_landmarks[0].landmark

                left_pts = [(int(landmarks[i].x * w), int(landmarks[i].y * h)) for i in LEFT_EYE]
                right_pts = [(int(landmarks[i].x * w), int(landmarks[i].y * h)) for i in RIGHT_EYE]

                left_ear = compute_ear(left_pts)
                right_ear = compute_ear(right_pts)
                ear_avg = (left_ear + right_ear) / 2.0
                ear_history.append(ear_avg)

                if ear_avg < EAR_THRESHOLD:
                    closed_counter += 1
                    if closed_counter >= CONSECUTIVE_FRAMES:
                        status_text = "DROWSINESS ALERT!"
                        status_color = (0, 0, 255)
                        if not was_drowsy:
                            drowsy_events += 1
                            was_drowsy = True
                        trigger_alarm_beep()
                    else:
                        status_text = "STATUS: EYES CLOSING"
                        status_color = (0, 215, 255)
                else:
                    if MIN_BLINK_FRAMES <= closed_counter < CONSECUTIVE_FRAMES:
                        blink_count += 1
                    closed_counter = 0
                    was_drowsy = False
                    status_text = "STATUS: ALERT"
                    status_color = (0, 200, 0)

                contour_color = (0, 0, 255) if closed_counter >= CONSECUTIVE_FRAMES else (0, 255, 0)
                cv2.polylines(frame, [np.array(left_pts, np.int32)], isClosed=True, color=contour_color, thickness=1)
                cv2.polylines(frame, [np.array(right_pts, np.int32)], isClosed=True, color=contour_color, thickness=1)

            curr_time = time.time()
            fps = 1.0 / max(curr_time - prev_time, 1e-6)
            prev_time = curr_time

            ear_display = f"{ear_avg:.2f}" if ear_avg is not None else "N/A"
            cv2.putText(frame, status_text, (20, 35), cv2.FONT_HERSHEY_SIMPLEX, 0.85, status_color, 2)
            cv2.putText(frame, f"EAR: {ear_display} | FPS: {fps:.1f}", (20, 70), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
            cv2.putText(frame, f"Blinks: {blink_count} | Closed Frames: {closed_counter}", (20, 100), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (255, 255, 255), 2)

            cv2.imshow("Drowsiness Detection (Press 'q' to quit)", frame)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break

    cap.release()
    cv2.destroyAllWindows()
    print(f"Session Summary -> Blinks: {blink_count}, Drowsy Events: {drowsy_events}, Frames Logged: {len(ear_history)}")


if __name__ == "__main__":
    main()
