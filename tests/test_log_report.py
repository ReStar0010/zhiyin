"""Unit tests for ime/log_report.py causal replay, numbers-only mode, and weekly stats."""

import contextlib
import io
import json
import os
import sys
import tempfile
import unittest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path[:0] = [os.path.join(ROOT, "ime"), os.path.join(ROOT, "zhiyin")]

import log_report as lr  # noqa: E402


class TestLogReportCausal(unittest.TestCase):
    def test_seed_personal_before_enforces_strict_cutoff(self):
        with tempfile.NamedTemporaryFile("w", suffix=".jsonl", delete=False, encoding="utf-8") as f:
            f.write(json.dumps({"ts": 1000, "text": "測試"}, ensure_ascii=False) + "\n")
            f.write(json.dumps({"ts": 2000, "text": "未來"}, ensure_ascii=False) + "\n")
            path = f.name
        try:
            personal = lr.eg.PersonalModel(os.devnull + ".none")
            readings = {"測試": (("ㄘㄜˋ", "ㄕˋ"),), "未來": (("ㄨㄟˋ", "ㄌㄞˊ"),)}
            occ = {"測試": 100, "未來": 100}
            seeded = lr.seed_personal_before(personal, path, 1500, readings, occ)
            self.assertEqual(seeded, 1)
            self.assertEqual(personal.uni["測試"], 1)
            self.assertEqual(personal.uni["未來"], 0)
        finally:
            os.unlink(path)

    def test_causal_replay_numbers_only_hides_words_and_no_future_leak(self):
        # First occurrence should NOT see future occurrences learned later.
        commits = [
            {
                "ts": 1000,
                "word": "時間",
                "symbols": "ㄕㄐ",
                "rank": 2,
                "context": "",
                "prev": None,
                "keys": ["g", "r", "⏎"],
            },
            {
                "ts": 2000,
                "word": "時間",
                "symbols": "ㄕㄐ",
                "rank": 1,
                "context": "",
                "prev": None,
                "keys": ["g", "r", "⏎"],
            },
        ]
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            lr.replay_report(
                commits,
                [],
                shown=10,
                causal=True,
                numbers_only=True,
                all_entries=commits,
                all_taken_back=[],
                seed_messages=None,
                use_lm=False,
            )
        out = buf.getvalue()
        self.assertIn("因果無洩漏", out)
        self.assertIn("單一詞回歸檢查", out)
        self.assertNotIn("時間", out)
        self.assertNotIn("ㄕㄐ", out)

    def test_weekly_report_outputs_mean_len_multiword_and_total_keys(self):
        # 2026-12-21 12:00 UTC in ms
        base_ts = 1797854400000
        entries = [
            {"ts": base_ts, "word": "測試", "symbols": "ㄘㄕ", "rank": 1, "keys": ["h", "g", "⏎"]},
            {"ts": base_ts + 1000, "word": "這個字測試", "symbols": "ㄓㄍㄗㄘㄕ", "rank": 1, "keys": ["5", "e", "y", "h", "g", "⌫", "g", "⏎"]},
        ]
        abandons = [
            {"ts": base_ts + 2000, "event": "abandon", "symbols": "ㄨㄅ", "keys": ["j", "1", "⎋"], "how": "esc"},
        ]
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            lr.weekly_report(entries, abandons)
        out = buf.getvalue()
        self.assertIn("每週趨勢", out)
        self.assertIn("2026-12-21", out)
        self.assertIn("50.0%", out)  # 1 of 2 commits is multi-word (not a single lexicon word)
        # 7 Chinese chars total, 11 commit keys + 3 abandon keys = 14 -> 2.00 total keys/char
        self.assertIn("2.00", out)


if __name__ == "__main__":
    unittest.main()
