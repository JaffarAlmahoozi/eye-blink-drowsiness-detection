import argparse
from pathlib import Path
import cv2
import matplotlib.pyplot as plt
import mediapipe as mp
from sklearn.metrics import ConfusionMatrixDisplay, accuracy_score, confusion_matrix, f1_score, precision_score, recall_score

from main import EAR_THRESHOLD, LEFT_EYE, RIGHT_EYE, compute_ear

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp"}


def evaluate_dataset(data_dir: Path):
    class_dirs = [d for d in data_dir.iterdir() if d.is_dir()]
    samples = []
    for d in class_dirs:
        name = d.name.lower()
        if any(k in name for k in ["closed", "drowsy", "1"]):
            label = 1
        elif any(k in name for k in ["open", "alert", "0"]):
            label = 0
        else:
            continue
        for img_path in d.iterdir():
            if img_path.suffix.lower() in IMAGE_EXTS:
                samples.append((img_path, label))

    if not samples:
        raise ValueError(f"No labeled image folders found in {data_dir}. Expected open/closed subfolders.")

    y_true = []
    y_pred = []
    ear_values = []

    mp_face_mesh = mp.solutions.face_mesh
    with mp_face_mesh.FaceMesh(static_image_mode=True, max_num_faces=1, refine_landmarks=True) as face_mesh:
        for img_path, label in samples:
            img = cv2.imread(str(img_path))
            if img is None:
                continue
            h, w, _ = img.shape
            rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
            res = face_mesh.process(rgb)
            if not res.multi_face_landmarks:
                continue

            lm = res.multi_face_landmarks[0].landmark
            left_pts = [(int(lm[i].x * w), int(lm[i].y * h)) for i in LEFT_EYE]
            right_pts = [(int(lm[i].x * w), int(lm[i].y * h)) for i in RIGHT_EYE]
            ear = 0.5 * (compute_ear(left_pts) + compute_ear(right_pts))

            pred = 1 if ear < EAR_THRESHOLD else 0
            y_true.append(label)
            y_pred.append(pred)
            ear_values.append(ear)

    acc = accuracy_score(y_true, y_pred)
    prec = precision_score(y_true, y_pred, zero_division=0)
    rec = recall_score(y_true, y_pred, zero_division=0)
    f1 = f1_score(y_true, y_pred, zero_division=0)

    print(f"Evaluated Samples: {len(y_true)}")
    print(f"Accuracy:  {acc * 100:.2f}%")
    print(f"Precision: {prec * 100:.2f}%")
    print(f"Recall:    {rec * 100:.2f}%")
    print(f"F1-Score:  {f1 * 100:.2f}%")

    cm = confusion_matrix(y_true, y_pred)
    disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=["Alert (0)", "Drowsy (1)"])
    disp.plot(cmap="Blues")
    plt.title("Eye State Confusion Matrix")
    plt.tight_layout()
    plt.savefig("confusion_matrix.png", dpi=200)
    plt.close()

    plt.figure(figsize=(9, 4))
    plt.plot(ear_values, label="EAR", linewidth=1.2)
    plt.axhline(EAR_THRESHOLD, color="red", linestyle="--", label=f"Threshold ({EAR_THRESHOLD})")
    plt.title("EAR Across Evaluated Samples")
    plt.xlabel("Sample Index")
    plt.ylabel("Eye Aspect Ratio (EAR)")
    plt.legend()
    plt.tight_layout()
    plt.savefig("ear_timeseries_plot.png", dpi=200)
    plt.close()
    print("Saved confusion_matrix.png and ear_timeseries_plot.png")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", type=Path, required=True, help="Path to dataset folder with open/closed subfolders")
    args = parser.parse_args()
    evaluate_dataset(args.data_dir)
