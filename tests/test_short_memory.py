#!/usr/bin/env python3
"""Tests of the engine's short memory: the words committed last
(engine/recent.py, engine/session.py) and those on the screen
(engine/on_screen.py)."""

import os
import sys
import unittest
from unittest import mock

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "zhiyin"))

from engine import PersonalModel, on_screen, tuning  # noqa: E402
from engine.on_screen import OnScreenWords  # noqa: E402
from engine.recent import RecentWords  # noqa: E402
from engine.session import Session  # noqa: E402


class TestRecentWords(unittest.TestCase):
    def test_share_is_out_of_a_full_window(self):
        recent = RecentWords(["程式", "記憶", "程式"])
        self.assertEqual(recent.share("程式"), 2 / tuning.RECENT_WORDS)
        self.assertEqual(recent.share("城市"), 0)

    def test_old_words_leave(self):
        recent = RecentWords(["程式"] + ["記憶"] * tuning.RECENT_WORDS)
        self.assertEqual(recent.share("程式"), 0)
        self.assertEqual(recent.share("記憶"), 1)

    def test_only_the_last_word_is_taken_back(self):
        recent = RecentWords(["程式", "記憶"])
        recent.take_back("程式")
        self.assertGreater(recent.share("程式"), 0)
        recent.take_back("記憶")
        self.assertEqual(recent.share("記憶"), 0)

    def test_english_does_not_count(self):
        self.assertEqual(RecentWords(["Rust"]).share("Rust"), 0)

    def test_undoing_a_commit_takes_its_words_back(self):
        lexicon = mock.Mock(**{"is_phrase.return_value": False})
        session = Session(lexicon, PersonalModel("no-such-folder/model.json"), on_change=lambda added: None)
        session.commit("程式", ("程式",))
        session.commit("記憶體", ("記憶", "體"))
        session.undo()
        self.assertEqual([session.recent.share(w) for w in ("記憶", "體", "記憶體")], [0, 0, 0])
        self.assertGreater(session.recent.share("程式"), 0)


def pairs(run):
    """A stand-in for the lexicon: every two characters are a word."""
    return [run[i:i + 2] for i in range(0, len(run), 2)]


class TestOnScreenWords(unittest.TestCase):
    def test_share_of_a_long_and_a_short_text(self):
        words = OnScreenWords(pairs)
        words.set_text("程式，記憶 Rust 程式")
        self.assertEqual(words.share("程式"), 2 / tuning.SCREEN_MIN_WORDS)
        self.assertEqual(words.share("式記"), 0)  # not across punctuation
        words.set_text("程式。" * 100)
        self.assertEqual(words.share("程式"), 1)

    def test_a_new_text_replaces_the_old(self):
        words = OnScreenWords(pairs)
        words.set_text("程式")
        words.set_text("")
        self.assertEqual(words.share("程式"), 0)

    def test_only_the_end_of_a_text_counts(self):
        words = OnScreenWords(pairs)
        words.set_text("程式" + "，" * tuning.SCREEN_CHARS)
        self.assertEqual(words.share("程式"), 0)

    def test_forgotten_after_a_while(self):
        words = OnScreenWords(pairs)
        words.set_text("程式")
        later = on_screen.time.monotonic() + tuning.SCREEN_TTL + 1
        with mock.patch.object(on_screen.time, "monotonic", return_value=later):
            self.assertEqual(words.share("程式"), 0)


if __name__ == "__main__":
    unittest.main()
