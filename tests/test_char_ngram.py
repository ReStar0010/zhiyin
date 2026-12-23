#!/usr/bin/env python3
"""Tests of the character n-gram's packed table and of the lattice's search
for keys whose last character is only begun (zhiyin/char_ngram.py)."""

import os
import pickle
import sys
import tempfile
import unittest

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "zhiyin"))

import char_ngram  # noqa: E402
from char_ngram import CharNgram, SyllableLattice  # noqa: E402

COUNTS = {
    "有": 50, "友": 20, "無": 30, "完": 10, "五": 40,
    "有無": 8, "有完": 6, "友五": 5, "沒有": 9, "有完有": 2, "沒有完": 4, "𠮷": 1, "有𠮷": 1,
}
READINGS = [("有", "ㄧㄡˇ"), ("友", "ㄧㄡˇ"), ("無", "ㄨˊ"), ("五", "ㄨˇ"), ("完", "ㄨㄢˊ")]


class TestPackedTable(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.path = os.path.join(folder.name, "char3.pkl")
        self.write(COUNTS)

    def write(self, counts):
        with open(self.path, "wb") as f:
            pickle.dump(counts, f)

    def test_the_packed_copy_has_the_same_counts(self):
        packed = char_ngram.save_packed(self.path)
        self.assertEqual(char_ngram.table_file(self.path), packed)
        ngram = CharNgram.load(self.path)
        self.assertEqual({text: ngram.count(text) for text in COUNTS}, COUNTS)
        self.assertIsNone(ngram.count("無有"))

    def test_a_table_newer_than_its_packed_copy_is_read_instead(self):
        packed = char_ngram.save_packed(self.path)
        self.write({**COUNTS, "有": 51})
        os.utime(packed, (0, 0))
        self.assertEqual(char_ngram.table_file(self.path), self.path)
        self.assertEqual(CharNgram.load(self.path).count("有"), 51)

    def test_the_packed_copy_alone_is_enough(self):
        packed = char_ngram.save_packed(self.path)
        os.remove(self.path)
        self.assertEqual(CharNgram.load(self.path).count("有無"), 8)
        os.remove(packed)
        self.assertIsNone(char_ngram.table_file(self.path))


class TestButLast(unittest.TestCase):
    def setUp(self):
        self.ngram = CharNgram(char_ngram.pack(COUNTS))
        self.lattice = SyllableLattice(self.ngram, READINGS, per_syllable=10, per_first=10, beam=10)

    def test_every_text_with_its_score(self):
        """ㄧㄡ whole, then ㄨ as the start of ㄨㄢ: not 無 or 五, which are ㄨ whole."""
        for left in ("", "沒", "他沒"):
            self.lattice.set_left(left)
            found = self.lattice.nbest_but_last("ㄧㄡㄨ", 10)
            expected = [(self.ngram.logp(text, left), text) for text in ("有完", "友完")]
            self.assertEqual([text for _, text in found], [text for _, text in sorted(expected, reverse=True)])
            for (score, _), (right_score, _) in zip(found, sorted(expected, reverse=True)):
                self.assertAlmostEqual(score, right_score)

    def test_nothing_to_begin(self):
        self.assertEqual(self.lattice.nbest_but_last("", 5), [])
        self.assertEqual(self.lattice.nbest_but_last("ㄨ", 5), [])
        self.assertEqual(self.lattice.nbest_but_last("ㄧㄡㄅ", 5), [])


if __name__ == "__main__":
    unittest.main()
