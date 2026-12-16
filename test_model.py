import json
import argparse
from pathlib import Path
import cv2
import numpy as np
import tf_keras as keras
from deepface import DeepFace

BASE_DIR = Path(__file__).resolve().parent
WEIGHTS_PATH = BASE_DIR / "face_classifier.weights.h5"
LABELS_JSON_PATH = BASE_DIR / "class_names.json"

MODEL_NAME = "Facenet512"
DETECTOR_BACKEND = "yunet"
CONFIDENCE_THRESHOLD = 0.60
PROCESS_EVERY_N_FRAMES = 3


def build_classifier(input_dim: int, num_classes: int) -> keras.Model:
    return keras.Sequential([
        keras.layers.Input(shape=(input_dim,)),
        keras.layers.Dense(128, activation="relu"),
        keras.layers.Dropout(0.3),
        keras.layers.Dense(num_classes, activation="softmax"),
    ])


def main():
    parser = argparse.ArgumentParser(description="Run live face recognition.")
    parser.add_argument("--camera-index", type=int, default=1)
    parser.add_argument("--confidence", type=float, default=CONFIDENCE_THRESHOLD)
    args = parser.parse_args()

    if not WEIGHTS_PATH.exists():
        raise FileNotFoundError(f"Weights file not found: {WEIGHTS_PATH}. Run train_classifier.py first.")
    if not LABELS_JSON_PATH.exists():
        raise FileNotFoundError(f"Labels file not found: {LABELS_JSON_PATH}. Run train_classifier.py first.")

    class_names = json.loads(LABELS_JSON_PATH.read_text(encoding="utf-8"))
    if not 0.0 <= args.confidence <= 1.0:
        parser.error("--confidence must be between 0.0 and 1.0")
    if len(class_names) < 2:
        raise RuntimeError("class_names.json must contain at least two classes.")

    model = build_classifier(input_dim=512, num_classes=len(class_names))
    model.load_weights(str(WEIGHTS_PATH))

    cap = cv2.VideoCapture(args.camera_index)
    if not cap.isOpened():
        raise RuntimeError(
            f"Could not open camera index {args.camera_index}. "
            "Try --camera-index 0 or another installed camera index."
        )

    frame_count = 0
    last_results = []
    print("Press 'q' to quit.")

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        # Mirror view horizontally
        frame = cv2.flip(frame, 1)
        frame_count += 1

        if frame_count % PROCESS_EVERY_N_FRAMES == 0:
            last_results = []
            small_frame = cv2.resize(frame, (0, 0), fx=0.5, fy=0.5)

            try:
                objs = DeepFace.represent(
                    img_path=small_frame,
                    model_name=MODEL_NAME,
                    detector_backend=DETECTOR_BACKEND,
                    align=True,
                    enforce_detection=False,
                )

                valid_objs = []
                embs = []

                for obj in objs:
                    if obj.get("face_confidence", 1.0) < 0.5:
                        continue
                    emb = np.array(obj["embedding"], dtype=np.float32)
                    norm = np.linalg.norm(emb)
                    if norm > 0:
                        emb = emb / norm
                    valid_objs.append(obj)
                    embs.append(emb)

                if embs:
                    batch_X = np.array(embs, dtype=np.float32)
                    probs_batch = model.predict(batch_X, verbose=0)

                    for obj, probs in zip(valid_objs, probs_batch):
                        best_idx = int(np.argmax(probs))
                        best_prob = float(probs[best_idx])

                        if best_prob >= args.confidence:
                            label = f"{class_names[best_idx]} ({best_prob:.2f})"
                            color = (0, 255, 0)
                        else:
                            label = f"Unknown ({best_prob:.2f})"
                            color = (0, 0, 255)

                        area = obj["facial_area"]
                        x = area["x"] * 2
                        y = area["y"] * 2
                        w = area["w"] * 2
                        h = area["h"] * 2
                        last_results.append((x, y, w, h, label, color))

            except Exception as e:
                print(f"Inference warning: {e}")

        for (x, y, w, h, label, color) in last_results:
            cv2.rectangle(frame, (x, y), (x + w, y + h), color, 2)
            cv2.putText(
                frame,
                label,
                (x, max(y - 10, 20)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                color,
                2,
            )

        cv2.imshow("Keras Mirror Face Recognition", frame)
        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()