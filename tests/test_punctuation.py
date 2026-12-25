"""Check punctuation commits in the daemon and key handling in an isolated macOS client."""

import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from ime.server import Service  # noqa: E402
from engine import PersonalModel  # noqa: E402
from engine.session import Session  # noqa: E402


class TestCommitText(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        personal = PersonalModel(os.path.join(folder.name, "model.json"))
        self.session = Session(mock.Mock(), personal, lambda added: None)
        # This in-memory service never saves. Avoid starting a permanent save worker.
        with mock.patch("ime.server.threading.Thread.start"):
            self.service = Service(self.session, log_path=None, precompute=False)

    def test_full_width_space_breaks_word_pairs(self):
        session = self.session
        session.commit("我們", ("我們",))
        self.assertEqual(session.prev, "我們")
        reply = self.service.handle({"op": "commit_text", "text": "\u3000"})
        self.assertTrue(reply["ok"], reply)
        self.assertEqual(session.context, "我們\u3000")
        self.assertIsNone(session.prev)
        session.commit("知道", ("知道",))
        self.assertNotIn(("我們", "知道"), session.personal.bi)

    def test_only_a_standalone_space_is_exempt_from_validation(self):
        for text in ("", None, "\n", "\t", "\r", "，\n", "\u3000\t", "我\u3000你"):
            with self.subTest(text=text):
                reply = self.service.handle({"op": "commit_text", "text": text})
                self.assertEqual(reply, {"ok": False, "error": "bad text"})
        for op in ("commit", "commit_english"):
            with self.subTest(op=op):
                reply = self.service.handle({"op": op, "word": "\u3000"})
                self.assertEqual(reply, {"ok": False, "error": "bad word"})


@unittest.skipUnless(sys.platform == "darwin" and shutil.which("swiftc"), "needs macOS and swiftc")
class TestPunctuation(unittest.TestCase):
    def test_marked_text_and_key_handling(self):
        tests = Path(__file__).resolve().parent
        mac = tests.parent / "ime" / "macos"
        sources = [
            "InputController.swift", "CandidatePanel.swift", "Punctuation.swift",
            "ScreenReader.swift", "ScreenText.swift", "UpdateChecker.swift",
        ]
        with tempfile.TemporaryDirectory() as folder:
            main = Path(folder) / "main.swift"
            program = Path(folder) / "check-punctuation"
            shutil.copyfile(tests / "PunctuationTest.swift", main)
            subprocess.run(
                ["swiftc", "-swift-version", "5", *(mac / name for name in sources), main, "-o", program],
                check=True,
            )
            result = subprocess.run(
                [program], env=dict(os.environ, CFFIXED_USER_HOME=folder),
                capture_output=True, text=True, timeout=20,
            )
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertEqual(result.stdout.strip(), "OK")


if __name__ == "__main__":
    unittest.main()
