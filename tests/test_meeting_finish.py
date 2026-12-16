import unittest
from unittest.mock import Mock

from meeting_engine import MeetingEngine


class MeetingFinishTests(unittest.TestCase):
    def test_finish_resets_live_state_when_summary_export_fails(self):
        engine = object.__new__(MeetingEngine)
        engine.export_summary_files = Mock(
            side_effect=OSError("summary storage unavailable")
        )
        engine.reset_voting_round = Mock()

        with self.assertRaisesRegex(OSError, "summary storage unavailable"):
            engine.finish_meeting()

        engine.reset_voting_round.assert_called_once_with(
            clear_mic_requests=True,
            clear_discussion=True,
            clear_attendance=True,
        )


if __name__ == "__main__":
    unittest.main()
