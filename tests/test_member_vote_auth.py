import threading
import time
import unittest
from unittest.mock import Mock, patch

import numpy as np

from meeting_engine import (
    MODEL_PATH,
    MeetingEngine,
    load_face_classifier,
    _seated_attendance_counts,
)


def make_engine() -> MeetingEngine:
    engine = object.__new__(MeetingEngine)
    engine.lock = threading.Lock()
    engine._queue_condition = threading.Condition()
    engine._latest_recognitions = {
        "member-session": {
            "name": "Member One",
            "confidence": 0.99,
            "timestamp": time.time(),
        }
    }
    engine._login_candidates = {}
    engine._login_boxes = {}
    engine._login_statuses = {}
    engine._login_rearm_required = set()
    engine._pending_frames = {}
    engine._pending_sessions = []
    engine._vote_authorizations = {}
    engine.seat_records = [{"Name": "Member One", "is_admin": 0}]
    engine.question = "Test proposal"
    engine.voting_open = True
    engine.voting_round_id = "round-1"
    engine.votes = {}
    engine._sync_from_disk_unlocked = Mock()
    engine._persist_state = Mock()
    return engine


class MemberVoteAuthorizationTests(unittest.TestCase):
    def test_verified_member_can_vote_only_once_per_round(self):
        engine = make_engine()

        self.assertTrue(
            engine.authorize_member_vote(
                "member-session",
                "Member One",
                "round-1",
            )
        )
        self.assertEqual(
            engine.cast_verified_vote("member-session", "Yes", "round-1"),
            (True, "Recorded vote: Yes"),
        )
        self.assertEqual(
            engine.cast_verified_vote("member-session", "No", "round-1"),
            (False, "Verify your face again before voting."),
        )
        engine._latest_recognitions["second-session"] = {
            "name": "Member One",
            "confidence": 0.99,
            "timestamp": time.time(),
        }
        self.assertFalse(
            engine.authorize_member_vote(
                "second-session",
                "Member One",
                "round-1",
            )
        )
        self.assertEqual(engine.votes, {"Member One": "Yes"})

    def test_rejects_mismatched_face_and_stale_round(self):
        engine = make_engine()

        self.assertFalse(
            engine.authorize_member_vote(
                "member-session",
                "Different Member",
                "round-1",
            )
        )
        self.assertFalse(
            engine.authorize_member_vote(
                "member-session",
                "Member One",
                "stale-round",
            )
        )
        self.assertEqual(engine.votes, {})

    def test_does_not_authorize_admin_to_cast_member_vote(self):
        engine = make_engine()
        engine.seat_records[0]["is_admin"] = 1

        self.assertFalse(
            engine.authorize_member_vote(
                "member-session",
                "Member One",
                "round-1",
            )
        )


class SeatedAttendanceCountTests(unittest.TestCase):
    def test_unseated_admins_and_unassigned_names_are_excluded(self):
        records = [
            {
                "Name": f"Member {index}",
                "Seat": f"{chr(65 + (index - 1) // 5)}-{(index - 1) % 5 + 1}",
            }
            for index in range(1, 31)
        ]
        records.extend(
            [
                {"Name": "Admin One", "Seat": "", "is_admin": 1},
                {"Name": "Admin Two", "Seat": "-", "is_admin": 1},
                {"Name": "No-seat member", "Seat": "", "is_admin": 0},
                {"Name": "", "Seat": "G5", "is_admin": 0},
            ]
        )
        present_members = {
            "Member 1",
            "Member 2",
            "Member 3",
            "Member 4",
            "Admin One",
            "Admin Two",
            "No-seat member",
        }

        self.assertEqual(
            _seated_attendance_counts(
                records,
                [record["Name"] for record in records if record["Name"]],
                present_members,
            ),
            (4, 26, 30, 5),
        )


class FaceClassifierLoadingTests(unittest.TestCase):
    def test_uses_direct_weights_when_keras_archive_loading_fails(self):
        with patch(
            "meeting_engine.keras.models.load_model",
            side_effect=ValueError("incompatible HDF5 paths"),
        ):
            model = load_face_classifier(MODEL_PATH, num_classes=32)
        predictions = model.predict(np.zeros((1, 512), dtype=np.float32), verbose=0)

        self.assertEqual(predictions.shape, (1, 32))
        self.assertTrue(np.isfinite(predictions).all())
        np.testing.assert_allclose(predictions.sum(axis=1), [1.0], atol=1e-6)


if __name__ == "__main__":
    unittest.main()
