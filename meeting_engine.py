import csv
from collections import deque
from datetime import datetime
from io import BytesIO
import json
from pathlib import Path
import threading
import time
import uuid
import zipfile
import cv2
from deepface import DeepFace
from deepface.modules.exceptions import SpoofDetected
from docx import Document
import h5py
import numpy as np
import pandas as pd
import tf_keras as keras

BASE_DIR = Path(__file__).resolve().parent
WEIGHTS_PATH = BASE_DIR / "face_classifier.weights.h5"
MODEL_PATH = BASE_DIR / "face_classifier.keras"
LABELS_PATH = BASE_DIR / "class_names.json"
MEMBERS_JSON_PATH = BASE_DIR / "parliament_members.json"
OUTPUT_DIR = BASE_DIR / "outputs"
RUNTIME_DIR = BASE_DIR / "runtime"
STATE_FILE_PATH = RUNTIME_DIR / "meeting_state.json"
ATTENDANCE_LOG_PATH = RUNTIME_DIR / "attendance_log.json"

LOGO_CANDIDATES = [
    BASE_DIR / "stitch_ui_for_mps" / "pyidaungsu_logo_b70124.png" / "screen.png",
    BASE_DIR / "pyidaungsu_logo_b70124.png",
    BASE_DIR / "screen.png",
]
EMBLEM_CANDIDATES = [
    BASE_DIR / "stitch_ui_for_mps" / "img_5479_6a7e9b.jpg" / "screen.jpeg",
    BASE_DIR / "img_5479_6a7e9b.jpg",
    BASE_DIR / "screen.jpeg",
]

CAMERA_INDEX = 1
MODEL_NAME = "Facenet512"
DETECTOR_BACKEND = "yunet"
CONFIDENCE_THRESHOLD = 0.60
PROCESS_EVERY_N_FRAMES = 3
PREVIEW_MAX_WIDTH = 640


def resolve_asset_path(candidates: list[Path]) -> Path | None:
    for p in candidates:
        if p.exists() and p.is_file():
            return p
    return None


def build_classifier(input_dim: int, num_classes: int) -> keras.Model:
    return keras.Sequential([
        keras.layers.Input(shape=(input_dim,)),
        keras.layers.Dense(128, activation="relu"),
        keras.layers.Dropout(0.3),
        keras.layers.Dense(num_classes, activation="softmax"),
    ])


def _load_classifier_weights_from_archive(
    model_path: Path,
    num_classes: int,
) -> keras.Model:
    model = build_classifier(input_dim=512, num_classes=num_classes)
    dense_layers = [
        layer for layer in model.layers if isinstance(layer, keras.layers.Dense)
    ]
    layer_weights: dict[str, dict[int, np.ndarray]] = {}

    def collect_weights(name, item):
        if not isinstance(item, h5py.Dataset):
            return
        parts = name.replace("\\", "/").strip("/").split("/")
        if len(parts) != 4 or parts[0] != "layers" or parts[2] != "vars":
            return
        try:
            variable_index = int(parts[3])
        except ValueError:
            return
        layer_weights.setdefault(parts[1], {})[variable_index] = item[()]

    with zipfile.ZipFile(model_path) as archive:
        weights_data = archive.read("model.weights.h5")
    with h5py.File(BytesIO(weights_data), "r") as weights_file:
        weights_file.visititems(collect_weights)

    for layer in dense_layers:
        expected_shapes = [tuple(weight.shape) for weight in layer.get_weights()]
        matching_weights = [
            weights
            for weights in layer_weights.values()
            if set(weights) >= {0, 1}
            and [tuple(weights[index].shape) for index in (0, 1)] == expected_shapes
        ]
        if len(matching_weights) != 1:
            raise ValueError(
                f"Expected one archived weight set for layer '{layer.name}', "
                f"found {len(matching_weights)}."
            )
        layer.set_weights([matching_weights[0][0], matching_weights[0][1]])

    return model


def load_face_classifier(model_path: Path, num_classes: int) -> keras.Model:
    try:
        return keras.models.load_model(str(model_path), compile=False)
    except (OSError, ValueError, RuntimeError) as model_error:
        try:
            return _load_classifier_weights_from_archive(model_path, num_classes)
        except (
            OSError,
            ValueError,
            RuntimeError,
            KeyError,
            zipfile.BadZipFile,
        ) as weights_error:
            raise RuntimeError(
                f"Full model loading failed ({model_error}); "
                f"direct weight loading failed ({weights_error})."
            ) from weights_error


def _normalized_seat_id(value: object) -> str | None:
    seat = str(value).strip().upper().replace("-", "").replace(" ", "")
    if len(seat) != 2 or seat[0] not in "ABCDEFG" or seat[1] not in "12345":
        return None
    return seat


def _seated_attendance_counts(
    seat_records: list[dict],
    all_members: list[str],
    present_members: set[str],
) -> tuple[int, int, int, int]:
    if seat_records:
        seated_names = []
        occupied_seats = set()
        for record in seat_records:
            name = str(record.get("Name", "")).strip()
            seat_id = _normalized_seat_id(record.get("Seat", ""))
            if name and seat_id:
                if name not in seated_names:
                    seated_names.append(name)
                occupied_seats.add(seat_id)
    else:
        seated_names = all_members[:35]
        occupied_seats = set(range(min(len(seated_names), 35)))

    present_count = sum(name in present_members for name in seated_names)
    total_count = len(seated_names)
    absent_count = total_count - present_count
    empty_count = max(35 - len(occupied_seats), 0)
    return present_count, absent_count, total_count, empty_count


def style_seating_dataframe(df: pd.DataFrame):
    def _style_cell(val):
        text = str(val)
        if text == "PRESENT":
            return "background-color: #16a34a; color: #ffffff; font-weight: bold;"
        if text == "ABSENT":
            return "background-color: #dc2626; color: #ffffff; font-weight: bold;"
        return ""

    return df.style.map(_style_cell, subset=["Attendance"])


class MeetingEngine:
    def __init__(self, enable_camera: bool = True):
        self.lock = threading.Lock()
        RUNTIME_DIR.mkdir(parents=True, exist_ok=True)

        self.class_names: list[str] = json.loads(LABELS_PATH.read_text(encoding="utf-8"))
        self.seat_records: list[dict] = []
        self.all_members: list[str] = list(self.class_names)
        self.load_seating_plan()

        self.present_members: set[str] = set()
        self.mic_requests: list[dict] = []
        self.discussion_log: list[dict] = []

        self.question: str = ""
        self.voting_open: bool = False
        self.votes: dict[str, str] = {}
        self.voting_round_id: str = ""
        self._vote_authorizations: dict[str, tuple[str, str, float]] = {}

        self.latest_frame_bgr: np.ndarray | None = None
        self.latest_frame_at: float | None = None
        self.latest_boxes: list[tuple[int, int, int, int, str, tuple[int, int, int]]] = []
        self._queue_condition = threading.Condition()
        self._pending_frames: dict[
            str | None,
            tuple[np.ndarray, float],
        ] = {}
        self._pending_sessions: deque[str | None] = deque()
        self._latest_recognitions: dict[str | None, dict[str, str | float]] = {}
        self._login_boxes: dict[str | None, list[tuple[int, int, int, int, str, tuple[int, int, int]]]] = {}
        self._login_candidates: dict[str | None, tuple[str, int]] = {}
        self._login_rearm_required: set[str | None] = set()
        self._login_attendance_recorded: set[str | None] = set()
        self._login_statuses: dict[str, str | None] = {}
        self.face_recognition_status = (
            "Loading face-recognition and anti-spoof models..."
            if enable_camera
            else None
        )
        self.camera_error: str | None = None
        self.running: bool = True
        self.camera_started_at = time.time() if enable_camera else None

        self._load_persisted_state()
        self._persist_state()

        self._thread: threading.Thread | None = None
        self._recognition_thread: threading.Thread | None = None
        if enable_camera:
            self._thread = threading.Thread(target=self._camera_loop, daemon=True)
            self._recognition_thread = threading.Thread(
                target=self._recognition_loop,
                daemon=True,
            )
            self._thread.start()
            self._recognition_thread.start()

    def submit_login_frame(self, session_id: str, frame: np.ndarray) -> None:
        if frame.size == 0:
            return

        with self.lock:
            model_failed = bool(
                self.face_recognition_status
                and self.face_recognition_status.startswith(
                    "Face-recognition model could not start:"
                )
            )
            if (
                not model_failed
                and (
                    self._recognition_thread is None
                    or not self._recognition_thread.is_alive()
                )
            ):
                self.face_recognition_status = (
                    "Loading face-recognition and anti-spoof models..."
                )
                self._recognition_thread = threading.Thread(
                    target=self._recognition_loop,
                    daemon=True,
                )
                self._recognition_thread.start()

        if not model_failed:
            self._queue_recognition_frame(frame, session_id)

    def _default_state_dict(self) -> dict:
        return {
            "present_members": [],
            "mic_requests": [],
            "discussion_log": [],
            "question": "",
            "voting_open": False,
            "votes": {},
            "voting_round_id": "",
        }

    def log_attendance(self, name: str, status: str = "PRESENT", source: str = "Face Recognition"):
        clean_name = name.strip()
        clean_status = status.strip().upper()
        if not clean_name:
            return
        if clean_status not in {"PRESENT", "ABSENT"}:
            return

        with self.lock:
            rec = {
                "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                "Member_ID": self._member_id_for_member(clean_name),
                "Name": clean_name,
                "Seat": self._seat_for_member(clean_name),
                "Role": self._role_for_member(clean_name),
                "Attendance": clean_status,
                "Source": source.strip() or "Manual",
            }

            attendance_log: list[dict] = []
            if ATTENDANCE_LOG_PATH.exists():
                try:
                    attendance_log = list(json.loads(
                        ATTENDANCE_LOG_PATH.read_text(encoding="utf-8")
                    ))
                except (json.JSONDecodeError, OSError):
                    attendance_log = []

            last_record = attendance_log[-1] if attendance_log else None
            if (
                last_record
                and last_record.get("Name") == clean_name
                and last_record.get("Attendance") == clean_status
            ):
                return

            attendance_log.append(rec)
            tmp_path = ATTENDANCE_LOG_PATH.with_suffix(".tmp")
            tmp_path.write_text(
                json.dumps(attendance_log, ensure_ascii=False, indent=2),
                encoding="utf-8",
            )
            tmp_path.replace(ATTENDANCE_LOG_PATH)

    def _member_id_for_member(self, name: str) -> str:
        for rec in self.seat_records:
            if rec["Name"].lower() == name.strip().lower():
                return rec["Member_ID"]
        return ""

    def _role_for_member(self, name: str) -> str:
        for rec in self.seat_records:
            if rec["Name"].lower() == name.strip().lower():
                return "Admin" if rec["is_admin"] == 1 else "Member"
        return "Member"

    def get_attendance_log(self) -> list[dict]:
        if not ATTENDANCE_LOG_PATH.exists():
            return []
        try:
            return list(json.loads(
                ATTENDANCE_LOG_PATH.read_text(encoding="utf-8")
            ))
        except (json.JSONDecodeError, OSError):
            return []

    def export_attendance_log(self) -> Path:
        OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
        stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        csv_path = OUTPUT_DIR / f"attendance_log_{stamp}.csv"
        attendance_log = self.get_attendance_log()
        fieldnames = [
            "timestamp",
            "Member_ID",
            "Name",
            "Seat",
            "Role",
            "Attendance",
            "Source",
        ]

        with csv_path.open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            for record in attendance_log:
                writer.writerow({
                    field: record.get(field, "") for field in fieldnames
                })
        return csv_path

    def _persist_state(self):
        payload = {
            "present_members": sorted(self.present_members),
            "mic_requests": self.mic_requests,
            "discussion_log": self.discussion_log,
            "question": self.question,
            "voting_open": self.voting_open,
            "votes": self.votes,
            "voting_round_id": self.voting_round_id,
        }
        tmp_path = STATE_FILE_PATH.with_suffix(".tmp")
        tmp_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
        tmp_path.replace(STATE_FILE_PATH)

    def _load_persisted_state(self):
        if not STATE_FILE_PATH.exists():
            return
        try:
            data = json.loads(STATE_FILE_PATH.read_text(encoding="utf-8"))
            self.present_members = set(data.get("present_members", []))
            self.mic_requests = list(data.get("mic_requests", []))
            self._normalize_mic_requests()
            self.discussion_log = list(data.get("discussion_log", []))
            self.question = str(data.get("question", ""))
            self.voting_open = bool(data.get("voting_open", False))
            self.votes = dict(data.get("votes", {}))
            self.voting_round_id = str(data.get("voting_round_id", ""))
        except Exception:
            pass

    def _sync_from_disk_unlocked(self):
        if not STATE_FILE_PATH.exists():
            return
        try:
            data = json.loads(STATE_FILE_PATH.read_text(encoding="utf-8"))
            self.present_members = set(data.get("present_members", []))
            self.mic_requests = list(data.get("mic_requests", []))
            self._normalize_mic_requests()
            self.discussion_log = list(data.get("discussion_log", []))
            self.question = str(data.get("question", ""))
            self.voting_open = bool(data.get("voting_open", False))
            self.votes = dict(data.get("votes", {}))
            self.voting_round_id = str(data.get("voting_round_id", ""))
        except Exception:
            pass

    def _normalize_mic_requests(self):
        for item in self.mic_requests:
            item.setdefault(
                "request_id",
                f"{item.get('name', 'Member')}:{item.get('time', '')}",
            )
            item.setdefault("status", "pending")

    def _seat_for_member(self, name: str) -> str:
        for rec in self.seat_records:
            if rec["Name"].lower() == name.strip().lower():
                return rec["Seat"] or "-"
        return "-"

    def get_members_info(self) -> list[dict]:
        with self.lock:
            return [dict(r) for r in self.seat_records]

    def load_seating_plan(self, json_path: Path = MEMBERS_JSON_PATH):
        with self.lock:
            self.seat_records = []
            if not json_path.exists():
                self.all_members = list(self.class_names)
                return

            records = []
            for row in json.loads(json_path.read_text(encoding="utf-8")):
                name = str(row.get("Name", "")).strip()
                if not name or name.lower() == "nan":
                    continue
                member_id = str(row.get("Member_ID", "")).strip()
                seat = str(row.get("Seat", "")).strip()
                constituency = str(row.get("Constituency", "")).strip()
                raw_admin = row.get("is_admin", 0)
                try:
                    is_admin = int(raw_admin) if pd.notna(raw_admin) else 0
                except (ValueError, TypeError):
                    is_admin = 0

                records.append({
                    "Member_ID": member_id,
                    "Name": name,
                    "Seat": seat,
                    "Constituency": constituency,
                    "is_admin": is_admin,
                })

            self.seat_records = records
            if records:
                self.all_members = list(dict.fromkeys(r["Name"] for r in records))
            else:
                self.all_members = list(self.class_names)

    def get_seating_dataframe(self) -> pd.DataFrame:
        snap = self.get_summary()
        present_set = set(snap["present_members"])

        with self.lock:
            records = list(self.seat_records)

        if records:
            rows = []
            for r in records:
                is_present = r["Name"] in present_set
                rows.append({
                    "Seat": r["Seat"],
                    "Member_ID": r["Member_ID"],
                    "Name": r["Name"],
                    "Constituency": r["Constituency"],
                    "Role": "Admin" if r["is_admin"] == 1 else "Member",
                    "Attendance": "PRESENT" if is_present else "ABSENT",
                })
            return pd.DataFrame(rows)

        rows = []
        for idx, member in enumerate(self.all_members, start=1):
            is_present = member in present_set
            rows.append({
                "Seat": f"Seat-{idx}",
                "Member_ID": f"M-{idx:02d}",
                "Name": member,
                "Constituency": "N/A",
                "Role": "Member",
                "Attendance": "PRESENT" if is_present else "ABSENT",
            })
        return pd.DataFrame(rows)

    def _camera_loop(self):
        cap = None
        camera_indices = [CAMERA_INDEX] + [
            index for index in range(4) if index != CAMERA_INDEX
        ]
        for camera_index in camera_indices:
            candidate = cv2.VideoCapture(camera_index)
            if not candidate.isOpened():
                candidate.release()
                continue

            ret, probe_frame = candidate.read()
            if (
                ret
                and probe_frame is not None
                and float(np.mean(probe_frame)) >= 2.0
            ):
                cap = candidate
                break
            candidate.release()

        if cap is None or not cap.isOpened():
            with self.lock:
                self.camera_error = "Could not open an available camera."
            return

        with self.lock:
            self.camera_error = None

        frame_count = 0
        consecutive_read_failures = 0
        last_boxes = []

        try:
            while self.running:
                ret, frame = cap.read()
                if not ret or frame is None:
                    consecutive_read_failures += 1
                    if consecutive_read_failures >= 20:
                        with self.lock:
                            self.camera_error = (
                                "Camera opened but is not returning video frames. "
                                "Check camera permissions and try again."
                            )
                    time.sleep(0.05)
                    continue

                if float(np.mean(frame)) < 2.0:
                    consecutive_read_failures += 1
                    if consecutive_read_failures >= 20:
                        with self.lock:
                            self.camera_error = (
                                "Camera is returning a blank frame. "
                                "Check the lens and lighting."
                            )
                    time.sleep(0.05)
                    continue

                consecutive_read_failures = 0
                with self.lock:
                    self.camera_error = None

                frame = cv2.flip(frame, 1)
                frame_count += 1

                if frame_count % PROCESS_EVERY_N_FRAMES == 0:
                    self._queue_recognition_frame(
                        cv2.resize(frame, (0, 0), fx=0.5, fy=0.5)
                    )

                with self.lock:
                    self.latest_frame_bgr = frame.copy()
                    self.latest_frame_at = time.time()
                    last_boxes = list(self.latest_boxes)

                for (x, y, w, h, label, color) in last_boxes:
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

                time.sleep(0.03)
        finally:
            cap.release()

    def _queue_recognition_frame(
        self,
        frame: np.ndarray,
        session_id: str | None = None,
    ):
        with self._queue_condition:
            if not self.running:
                return
            if session_id not in self._pending_frames:
                self._pending_sessions.append(session_id)
            self._pending_frames[session_id] = (frame, time.monotonic())
            self._queue_condition.notify()

    def _next_recognition_frame(
        self,
    ) -> tuple[str | None, np.ndarray, float] | None:
        with self._queue_condition:
            while self.running and not self._pending_sessions:
                self._queue_condition.wait(timeout=0.5)
            if not self.running:
                return None

            session_id = self._pending_sessions.popleft()
            frame, queued_at = self._pending_frames.pop(session_id)
            return session_id, frame, queued_at

    def _recognition_loop(self):
        try:
            model = load_face_classifier(MODEL_PATH, len(self.class_names))
            if model.input_shape[-1] != 512:
                raise ValueError(
                    f"Face model expects {model.input_shape[-1]} inputs; expected 512."
                )
            if model.output_shape[-1] != len(self.class_names):
                raise ValueError(
                    f"Face model has {model.output_shape[-1]} classes; "
                    f"expected {len(self.class_names)}."
                )
        except (OSError, ValueError, RuntimeError) as exc:
            with self.lock:
                self.face_recognition_status = (
                    f"Face-recognition model could not start: {exc}"
                )
            return

        with self.lock:
            self.face_recognition_status = None

        while self.running:
            pending_frame = self._next_recognition_frame()
            if pending_frame is None:
                continue
            session_id, small_frame, queued_at = pending_frame
            if time.monotonic() - queued_at > 3:
                self._update_login_recognition(session_id, None, None)
                continue

            login_candidate_name = None
            login_candidate_confidence = None
            last_boxes = []
            recognition_status = None

            try:
                objs = DeepFace.represent(
                    img_path=small_frame,
                    model_name=MODEL_NAME,
                    detector_backend=DETECTOR_BACKEND,
                    align=True,
                    enforce_detection=False,
                    anti_spoofing=True,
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
                    probs_batch = model.predict(
                        np.array(embs, dtype=np.float32),
                        verbose=0,
                    )
                    for obj, probs in zip(valid_objs, probs_batch):
                        best_idx = int(np.argmax(probs))
                        best_prob = float(probs[best_idx])
                        area = obj["facial_area"]
                        x, y, w, h = (
                            int(area["x"]),
                            int(area["y"]),
                            int(area["w"]),
                            int(area["h"]),
                        )

                        if best_prob >= CONFIDENCE_THRESHOLD:
                            person = self.class_names[best_idx]
                            label = person
                            color = (0, 255, 0)
                            if (
                                len(objs) == 1
                                and len(valid_objs) == 1
                            ):
                                login_candidate_name = person
                                login_candidate_confidence = best_prob
                        else:
                            label = "Unknown"
                            color = (0, 0, 255)

                        last_boxes.append((x, y, w, h, label, color))
            except SpoofDetected:
                recognition_status = "Spoof detected. Sign in with a live face."
            except Exception as exc:
                print(f"Inference warning: {exc}")
                recognition_status = (
                    "Face verification is unavailable. Access remains locked."
                )

            attendance_confirmed = self._update_login_recognition(
                session_id,
                login_candidate_name,
                login_candidate_confidence,
            )
            if attendance_confirmed and login_candidate_name is not None:
                self.mark_present(login_candidate_name)
            with self.lock:
                if session_id is None:
                    self.latest_boxes = last_boxes
                    self.face_recognition_status = recognition_status
                else:
                    self._login_statuses[session_id] = recognition_status
                    self._login_boxes[session_id] = last_boxes

    def _update_login_recognition(
        self,
        session_id: str | None,
        name: str | None,
        confidence: float | None,
    ) -> bool:
        with self.lock:
            if session_id in self._login_rearm_required:
                if name is None:
                    self._login_rearm_required.discard(session_id)
                self._login_candidates.pop(session_id, None)
                self._latest_recognitions.pop(session_id, None)
                return False

            if name is None or confidence is None:
                self._login_candidates.pop(session_id, None)
                self._latest_recognitions.pop(session_id, None)
                return False

            previous = self._login_candidates.get(session_id)
            if previous is not None and name == previous[0]:
                candidate_count = previous[1] + 1
            else:
                candidate_count = 1
            self._login_candidates[session_id] = (name, candidate_count)

            if candidate_count >= 3:
                self._latest_recognitions[session_id] = {
                    "name": name,
                    "confidence": float(confidence),
                    "timestamp": time.time(),
                }
                if session_id not in self._login_attendance_recorded:
                    self._login_attendance_recorded.add(session_id)
                    return True
            return False

    def get_latest_recognition(
        self,
        session_id: str | None = None,
    ) -> dict[str, str | float] | None:
        with self.lock:
            recognition = self._latest_recognitions.get(session_id)
            if recognition is None:
                return None
            if time.time() - float(recognition["timestamp"]) > 2:
                self._latest_recognitions.pop(session_id, None)
                return None
            return dict(recognition)

    def get_face_recognition_status(
        self,
        session_id: str | None = None,
    ) -> str | None:
        with self.lock:
            if session_id is not None and session_id in self._login_statuses:
                return self._login_statuses[session_id]
            return self.face_recognition_status

    def get_login_boxes(
        self,
        session_id: str,
    ) -> list[tuple[int, int, int, int, str, tuple[int, int, int]]]:
        with self.lock:
            return list(self._login_boxes.get(session_id, []))

    def clear_latest_recognition(self, session_id: str | None = None):
        with self.lock:
            self._latest_recognitions.pop(session_id, None)
            getattr(self, "_login_boxes", {}).pop(session_id, None)
            self._login_candidates.pop(session_id, None)
            self._login_rearm_required.add(session_id)
            if session_id is not None:
                self._login_statuses.pop(session_id, None)
        with self._queue_condition:
            self._pending_frames.pop(session_id, None)
            try:
                self._pending_sessions.remove(session_id)
            except ValueError:
                pass

    def mark_present(self, name: str):
        with self.lock:
            self._sync_from_disk_unlocked()
            if name in self.all_members and name not in self.present_members:
                self.present_members.add(name)
                self._persist_state()
        self.log_attendance(name, "PRESENT")

    def reset_attendance(self):
        with self.lock:
            self.present_members = set()
            self._persist_state()

            attendance_log: list[dict] = []
            if ATTENDANCE_LOG_PATH.exists():
                try:
                    attendance_log = list(json.loads(
                        ATTENDANCE_LOG_PATH.read_text(encoding="utf-8")
                    ))
                except (json.JSONDecodeError, OSError):
                    attendance_log = []
            now = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
            for name in self.all_members:
                attendance_log.append({
                    "timestamp": now,
                    "Member_ID": self._member_id_for_member(name),
                    "Name": name,
                    "Seat": self._seat_for_member(name),
                    "Role": self._role_for_member(name),
                    "Attendance": "ABSENT",
                    "Source": "Session Reset",
                })
            tmp_path = ATTENDANCE_LOG_PATH.with_suffix(".tmp")
            tmp_path.write_text(
                json.dumps(attendance_log, ensure_ascii=False, indent=2),
                encoding="utf-8",
            )
            tmp_path.replace(ATTENDANCE_LOG_PATH)

    def request_mic(self, speaker_name: str, topic: str = ""):
        clean_name = speaker_name.strip() or "Member"
        clean_topic = topic.strip() or "General Floor Discussion"
        now_str = datetime.now().strftime("%H:%M:%S")
        with self.lock:
            self._sync_from_disk_unlocked()
            seat = self._seat_for_member(clean_name)
            for item in self.mic_requests:
                if (
                    item["name"].lower() == clean_name.lower()
                    and item.get("status", "pending") == "pending"
                ):
                    item["topic"] = clean_topic
                    item["time"] = now_str
                    self._persist_state()
                    return
            self.mic_requests.append({
                "request_id": uuid.uuid4().hex,
                "name": clean_name,
                "topic": clean_topic,
                "seat": seat,
                "time": now_str,
                "status": "pending",
            })
            self._persist_state()

    def update_mic_request(self, request_id: str, status: str) -> bool:
        normalized_status = status.strip().lower()
        if normalized_status not in {"approved", "declined"}:
            return False
        with self.lock:
            self._sync_from_disk_unlocked()
            for item in self.mic_requests:
                if (
                    item.get("request_id") == request_id
                    and item.get("status", "pending") == "pending"
                ):
                    item["status"] = normalized_status
                    item["resolved_time"] = datetime.now().strftime("%H:%M:%S")
                    self._persist_state()
                    return True
        return False

    def add_discussion_note(self, speaker_name: str, note: str):
        clean_speaker = speaker_name.strip() or "Chair / Member"
        clean_note = note.strip()
        if not clean_note:
            return
        with self.lock:
            self._sync_from_disk_unlocked()
            self.discussion_log.append({
                "speaker": clean_speaker,
                "note": clean_note,
                "time": datetime.now().strftime("%H:%M:%S"),
            })
            self._persist_state()

    def upload_question(self, text: str):
        with self.lock:
            self._sync_from_disk_unlocked()
            self.question = text.strip()
            self.voting_open = True
            self.votes = {}
            self.voting_round_id = uuid.uuid4().hex
            self._vote_authorizations.clear()
            self._persist_state()

    def close_voting(self):
        with self.lock:
            self._sync_from_disk_unlocked()
            self.voting_open = False
            self._persist_state()

    def reset_voting_round(
        self,
        clear_mic_requests: bool = False,
        clear_discussion: bool = False,
        clear_attendance: bool = False,
    ):
        with self.lock:
            self._sync_from_disk_unlocked()
            self.question = ""
            self.voting_open = False
            self.votes = {}
            self.voting_round_id = ""
            self._vote_authorizations.clear()
            if clear_mic_requests:
                self.mic_requests = []
            if clear_discussion:
                self.discussion_log = []
            self._persist_state()
        if clear_attendance:
            self.reset_attendance()

    def cast_vote(self, voter_id: str, choice: str) -> tuple[bool, str]:
        if choice not in {"Yes", "No", "Abstain"}:
            return False, "Invalid choice."
        with self.lock:
            self._sync_from_disk_unlocked()
            if not self.voting_open or not self.question:
                return False, "Voting is currently closed."
            self.votes[voter_id] = choice
            self._persist_state()
            return True, f"Recorded vote: {choice}"

    def reset_login_verification(self, session_id: str) -> None:
        with self.lock:
            self._latest_recognitions.pop(session_id, None)
            self._login_candidates.pop(session_id, None)
            self._login_boxes.pop(session_id, None)
            self._login_statuses.pop(session_id, None)
            self._login_rearm_required.discard(session_id)
            self._vote_authorizations.pop(session_id, None)
        with self._queue_condition:
            self._pending_frames.pop(session_id, None)
            try:
                self._pending_sessions.remove(session_id)
            except ValueError:
                pass

    def authorize_member_vote(
        self,
        session_id: str,
        member_name: str,
        voting_round_id: str,
    ) -> bool:
        recognition = self.get_latest_recognition(session_id)
        if recognition is None or recognition.get("name") != member_name:
            return False

        with self.lock:
            self._sync_from_disk_unlocked()
            if (
                not self.voting_open
                or not self.question
                or not voting_round_id
                or voting_round_id != self.voting_round_id
            ):
                return False

            matching_members = [
                member
                for member in self.seat_records
                if member.get("Name") == member_name
            ]
            try:
                is_member = (
                    len(matching_members) == 1
                    and int(matching_members[0].get("is_admin", -1)) == 0
                )
            except (TypeError, ValueError):
                is_member = False
            if not is_member or member_name in self.votes:
                return False

            self._vote_authorizations[session_id] = (
                member_name,
                voting_round_id,
                time.monotonic() + 90,
            )
            return True

    def cast_verified_vote(
        self,
        session_id: str,
        choice: str,
        voting_round_id: str,
    ) -> tuple[bool, str]:
        if choice not in {"Yes", "No", "Abstain"}:
            return False, "Invalid choice."
        with self.lock:
            self._sync_from_disk_unlocked()
            authorization = self._vote_authorizations.get(session_id)
            if (
                authorization is None
                or authorization[1] != voting_round_id
                or authorization[2] < time.monotonic()
                or voting_round_id != self.voting_round_id
            ):
                self._vote_authorizations.pop(session_id, None)
                return False, "Verify your face again before voting."
            if not self.voting_open or not self.question:
                self._vote_authorizations.pop(session_id, None)
                return False, "Voting is currently closed."

            member_name = authorization[0]
            if member_name in self.votes:
                self._vote_authorizations.pop(session_id, None)
                return False, "This member has already voted in this round."

            self.votes[member_name] = choice
            self._vote_authorizations.pop(session_id, None)
            self._persist_state()
            return True, f"Recorded vote: {choice}"

    def has_member_voted(self, member_name: str) -> bool:
        with self.lock:
            self._sync_from_disk_unlocked()
            return member_name in self.votes

    def get_frame_copy(self) -> tuple[np.ndarray | None, str | None]:
        with self.lock:
            if (
                self.latest_frame_bgr is not None
                and self.latest_frame_at is not None
                and time.time() - self.latest_frame_at <= 2
            ):
                frame = self.latest_frame_bgr.copy()
                if frame.shape[1] > PREVIEW_MAX_WIDTH:
                    height = round(
                        frame.shape[0] * PREVIEW_MAX_WIDTH / frame.shape[1]
                    )
                    frame = cv2.resize(
                        frame,
                        (PREVIEW_MAX_WIDTH, height),
                        interpolation=cv2.INTER_AREA,
                    )
                return frame, self.camera_error
            self.latest_frame_bgr = None
            self.latest_frame_at = None
            if (
                self._thread is not None
                and self.camera_started_at is not None
                and time.time() - self.camera_started_at > 30
                and self.camera_error is None
            ):
                self.camera_error = (
                    "No live camera frames are arriving. Check camera access "
                    "and restart the app."
                )
            return None, self.camera_error

    def get_summary(self) -> dict:
        with self.lock:
            self._sync_from_disk_unlocked()
            present = [m for m in self.all_members if m in self.present_members]
            absent = [m for m in self.all_members if m not in self.present_members]
            total_members = len(self.all_members)
            present_count = len(present)
            (
                seated_present_count,
                seated_absent_count,
                seated_total_count,
                empty_count,
            ) = _seated_attendance_counts(
                self.seat_records,
                self.all_members,
                self.present_members,
            )
            quorum_ok = total_members > 0 and (present_count * 3 >= total_members * 2)

            yes_count = sum(1 for v in self.votes.values() if v == "Yes")
            no_count = sum(1 for v in self.votes.values() if v == "No")
            abstain_count = sum(1 for v in self.votes.values() if v == "Abstain")

            return {
                "date": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                "question": self.question,
                "voting_open": self.voting_open,
                "voting_round_id": self.voting_round_id,
                "total_members": total_members,
                "present_count": present_count,
                "absent_count": len(absent),
                "seated_present_count": seated_present_count,
                "seated_absent_count": seated_absent_count,
                "seated_total_count": seated_total_count,
                "empty_count": empty_count,
                "present_members": present,
                "absent_members": absent,
                "quorum_ok": quorum_ok,
                "meeting_status": "MEETING OK" if quorum_ok else "MEETING NOT OK",
                "mic_requests": [dict(x) for x in self.mic_requests],
                "discussion_log": [dict(x) for x in self.discussion_log],
                "attendance_log": self.get_attendance_log(),
                "total_votes": len(self.votes),
                "yes_count": yes_count,
                "no_count": no_count,
                "abstain_count": abstain_count,
            }

    def export_summary_files(self) -> tuple[Path, Path]:
        snap = self.get_summary()
        OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
        stamp = datetime.now().strftime("%Y%m%d_%H%M%S")

        docx_path = OUTPUT_DIR / f"meeting_summary_{stamp}.docx"
        csv_path = OUTPUT_DIR / f"meeting_summary_{stamp}.csv"

        discussion_summary = (
            " | ".join(
                f"[{d['time']}] {d['speaker']}: {d['note']}" for d in snap["discussion_log"]
            )
            or "No discussion notes recorded"
        )

        rows = [
            ("Date", snap["date"]),
            ("Question", snap["question"] or "No question uploaded"),
            ("Total Members", str(snap["total_members"])),
            ("Present Members", ", ".join(snap["present_members"]) or "None"),
            ("Absent Members", ", ".join(snap["absent_members"]) or "None"),
            ("Discussion Question", snap["question"] or "No discussion question uploaded"),
            ("Floor Discussion Log", discussion_summary),
            ("Total No. of Voting", str(snap["total_votes"])),
            ("Total Yes", str(snap["yes_count"])),
            ("Total No", str(snap["no_count"])),
            ("Total Abstain", str(snap["abstain_count"])),
            ("Meeting Status (2/3 Rule)", snap["meeting_status"]),
        ]

        doc = Document()
        doc.add_heading("Pyidaungsu Hluttaw Meeting Summary Report", level=1)
        table = doc.add_table(rows=1, cols=2)
        table.style = "Table Grid"
        table.rows[0].cells[0].text = "Field"
        table.rows[0].cells[1].text = "Value"
        for field, val in rows:
            cells = table.add_row().cells
            cells[0].text = field
            cells[1].text = val
        doc.save(str(docx_path))

        with csv_path.open("w", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            writer.writerow(["Field", "Value"])
            for field, val in rows:
                writer.writerow([field, val])

        return docx_path, csv_path

    def finish_meeting(self) -> tuple[Path, Path]:
        try:
            summary_files = self.export_summary_files()
        finally:
            self.reset_voting_round(
                clear_mic_requests=True,
                clear_discussion=True,
                clear_attendance=True,
            )
        return summary_files

    def get_latest_summary_files(self, create_if_missing: bool = True) -> tuple[Path | None, Path | None]:
        OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
        docx_files = sorted(
            OUTPUT_DIR.glob("meeting_summary_*.docx"),
            key=lambda p: p.stat().st_mtime,
            reverse=True,
        )
        csv_files = sorted(
            OUTPUT_DIR.glob("meeting_summary_*.csv"),
            key=lambda p: p.stat().st_mtime,
            reverse=True,
        )

        if docx_files and csv_files:
            return docx_files[0], csv_files[0]

        if create_if_missing:
            return self.export_summary_files()

        return None, None