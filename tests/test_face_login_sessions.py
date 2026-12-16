import base64
import threading
import unittest
from collections import deque
from types import SimpleNamespace
from unittest.mock import patch

import cv2
import numpy as np

from browser_camera import browser_camera_frame
from meeting_engine import MeetingEngine


def make_engine() -> MeetingEngine:
    engine = object.__new__(MeetingEngine)
    engine.lock = threading.Lock()
    engine._latest_recognitions = {}
    engine._login_candidates = {}
    engine._login_rearm_required = set()
    engine._login_attendance_recorded = set()
    engine._login_statuses = {}
    engine._queue_condition = threading.Condition()
    engine._pending_frames = {}
    engine._pending_sessions = deque()
    engine.running = True
    return engine


class FaceLoginSessionTests(unittest.TestCase):
    def test_browser_camera_jpeg_is_decoded_for_recognition(self):
        image = np.full((12, 16, 3), 127, dtype=np.uint8)
        encoded, jpeg = cv2.imencode(".jpg", image)
        self.assertTrue(encoded)
        payload = base64.b64encode(jpeg.tobytes()).decode("ascii")

        with patch(
            "browser_camera._BROWSER_CAMERA",
            return_value=SimpleNamespace(frame=payload),
        ):
            frame = browser_camera_frame("camera-test")

        self.assertIsNotNone(frame)
        self.assertEqual(frame.shape, (12, 16, 3))

    def test_recognition_and_logout_rearming_are_isolated_by_session(self):
        engine = make_engine()

        for _ in range(3):
            engine._update_login_recognition("admin-session", "Admin", 0.9)
            engine._update_login_recognition("member-session", "Member", 0.9)

        self.assertEqual(
            engine.get_latest_recognition("admin-session")["name"],
            "Admin",
        )
        self.assertEqual(
            engine.get_latest_recognition("member-session")["name"],
            "Member",
        )

        engine.clear_latest_recognition("admin-session")
        for _ in range(3):
            engine._update_login_recognition("admin-session", "Admin", 0.9)
        self.assertIsNone(engine.get_latest_recognition("admin-session"))
        self.assertIsNotNone(engine.get_latest_recognition("member-session"))

        engine._update_login_recognition("admin-session", None, None)
        for _ in range(3):
            engine._update_login_recognition("admin-session", "Admin", 0.9)
        self.assertEqual(
            engine.get_latest_recognition("admin-session")["name"],
            "Admin",
        )

    def test_pending_frames_keep_latest_frame_per_session_without_starvation(self):
        engine = make_engine()
        old_admin_frame = np.zeros((2, 2, 3), dtype=np.uint8)
        latest_admin_frame = np.ones((2, 2, 3), dtype=np.uint8)
        member_frame = np.full((2, 2, 3), 2, dtype=np.uint8)

        engine._queue_recognition_frame(old_admin_frame, "admin-session")
        engine._queue_recognition_frame(member_frame, "member-session")
        engine._queue_recognition_frame(latest_admin_frame, "admin-session")

        admin = engine._next_recognition_frame()
        member = engine._next_recognition_frame()

        self.assertEqual(admin[0], "admin-session")
        self.assertEqual(int(admin[1][0, 0, 0]), 1)
        self.assertEqual(member[0], "member-session")
        self.assertEqual(int(member[1][0, 0, 0]), 2)


if __name__ == "__main__":
    unittest.main()
