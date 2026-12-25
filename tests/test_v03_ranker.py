"""Behavioral & monotonicity tests for Zhiyin v0.3 ranking (A0829 + A0615)."""

import os
import sys
import tempfile
import unittest
from unittest import mock

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "zhiyin"))

import engine as eg  # noqa: E402
from engine import core as eg_core, lexicon as eg_lexicon, tuning  # noqa: E402

NO_FILE = os.devnull + ".none"


def _write_v03_synthetic_lexicon(lex_dir):
    """Minimal self-contained McBopomofo lexicon so v0.3 ranking tests run in CI
    even when ZHIYIN_DATA points to a nonexistent directory."""
    os.makedirs(lex_dir, exist_ok=True)
    with open(os.path.join(lex_dir, "BPMFBase.txt"), "w", encoding="utf-8") as f:
        f.write(
            "時 ㄕˊ shi2 g6 big5\n"
            "間 ㄐㄧㄢ jian1 ru0 big5\n"
            "世 ㄕˋ shi4 g4 big5\n"
            "界 ㄐㄧㄝˋ jie4 ru,4 big5\n"
            "設 ㄕㄜˋ she4 gk4 big5\n"
            "計 ㄐㄧˋ ji4 ru4 big5\n"
            "事 ㄕˋ shi4 g4 big5\n"
            "件 ㄐㄧㄢˋ jian4 ru04 big5\n"
            "實 ㄕˊ shi2 g6 big5\n"
            "際 ㄐㄧˋ ji4 ru4 big5\n"
            "覺 ㄐㄩㄝˊ jue2 rm,6 big5\n"
            "得 ㄉㄜ˙ de5 2k7 big5\n"
            "決 ㄐㄩㄝˊ jue2 rm,6 big5\n"
            "定 ㄉㄧㄥˋ ding4 2u/4 big5\n"
            "進 ㄐㄧㄣˋ jin4 rup4 big5\n"
            "度 ㄉㄨˋ du4 2j4 big5\n"
            "簡 ㄐㄧㄢˇ jian3 ru03 big5\n"
            "單 ㄉㄢ dan1 20 big5\n"
            "階 ㄐㄧㄝ jie1 ru, big5\n"
            "段 ㄉㄨㄢˋ duan4 2j04 big5\n"
            "知 ㄓ zhi1 5 big5\n"
            "道 ㄉㄠˋ dao4 2l4 big5\n"
            "值 ㄓˊ zhi2 56 big5\n"
            "制 ㄓˋ zhi4 54 big5\n"
            "重 ㄓㄨㄥˋ zhong4 5j/4 big5\n"
            "點 ㄉㄧㄢˇ dian3 2u03 big5\n"
            "找 ㄓㄠˇ zhao3 5l3 big5\n"
            "到 ㄉㄠˋ dao4 2l4 big5\n"
            "這 ㄓㄜˋ zhe4 5k4 big5\n"
            "整 ㄓㄥˇ zheng3 5/3 big5\n"
            "個 ㄍㄜ˙ ge5 ek7 big5\n"
            "音 ㄧㄣ yin1 up big5\n"
            "測 ㄘㄜˋ ce4 hk4 big5\n"
            "試 ㄕˋ shi4 g4 big5\n"
        )
    with open(os.path.join(lex_dir, "BPMFMappings.txt"), "w", encoding="utf-8") as f:
        f.write(
            "時間 ㄕˊ ㄐㄧㄢ\n"
            "世界 ㄕˋ ㄐㄧㄝˋ\n"
            "設計 ㄕㄜˋ ㄐㄧˋ\n"
            "事件 ㄕˋ ㄐㄧㄢˋ\n"
            "實際 ㄕˊ ㄐㄧˋ\n"
            "覺得 ㄐㄩㄝˊ ㄉㄜ˙\n"
            "決定 ㄐㄩㄝˊ ㄉㄧㄥˋ\n"
            "進度 ㄐㄧㄣˋ ㄉㄨˋ\n"
            "簡單 ㄐㄧㄢˇ ㄉㄢ\n"
            "階段 ㄐㄧㄝ ㄉㄨㄢˋ\n"
            "知道 ㄓ ㄉㄠˋ\n"
            "值得 ㄓˊ ㄉㄜ˙\n"
            "制度 ㄓˋ ㄉㄨˋ\n"
            "重點 ㄓㄨㄥˋ ㄉㄧㄢˇ\n"
            "找到 ㄓㄠˇ ㄉㄠˋ\n"
            "這個 ㄓㄜˋ ㄍㄜ˙\n"
            "整個 ㄓㄥˇ ㄍㄜ˙\n"
        )
    with open(os.path.join(lex_dir, "phrase.occ"), "w", encoding="utf-8") as f:
        f.write(
            "時間 9000\n世界 8000\n設計 7000\n事件 6000\n實際 5000\n"
            "覺得 9000\n決定 8000\n進度 7000\n簡單 6000\n階段 5000\n"
            "知道 9000\n值得 8000\n制度 7000\n重點 6000\n找到 5000\n"
            "這個 9000\n整個 7500\n"
            "知 5000\n音 4000\n測 3500\n試 3500\n這 7000\n整 4000\n個 8000\n"
        )


class _StubLM:
    """Deterministic single-token LM stub for CI testing without model weights."""

    commit_token_id = None
    _SCORES = {
        "時間": -2.0, "世界": -2.2, "設計": -2.4, "事件": -2.6, "實際": -2.8,
        "覺得": -2.0, "決定": -2.2, "進度": -2.4, "簡單": -2.6, "階段": -2.8,
        "知道": -2.0, "值得": -2.2, "制度": -2.4, "重點": -2.6, "找到": -2.8,
        "這個": -2.0, "整個": -2.4,
    }

    def __init__(self):
        self._prefix_lp = {}

    def has_tree_kernel(self):
        return False

    def reset(self, text):
        pass

    def feed(self, added):
        pass

    def clear_prefix_cache(self):
        self._prefix_lp.clear()

    def encode_cand(self, word):
        return [1]

    def first_token(self, words):
        return [self._SCORES.get(w, -4.0) for w in words], [1] * len(words)

    def partial_score(self, word, cw=0.0):
        return None, False

    def score_tree(self, words, cw=0.0):
        return [self._SCORES.get(w, -4.0) for w in words]


class _V03BehaviorMixin:
    """Shared v0.3 ranking & monotonicity checks across synthetic and real LMs."""

    def _new_engine(self, personal):
        raise NotImplementedError

    def test_v03_model_loaded_and_monotone(self):
        eng = self._new_engine(eg.PersonalModel(NO_FILE))
        self.assertTrue(eng.v03.ready)
        rng = np.random.default_rng(7)
        X = rng.normal(-3.0, 2.5, size=(200, 20)).astype(np.float32)
        X[:, 9] = np.abs(X[:, 9])
        mono = eng.v03.verify_deletion_monotonicity(X)
        self.assertTrue(mono["passed"], f"Deletion monotonicity violated: {mono}")

    def test_online_learning_2key_commit_5x_reaches_rank1(self):
        """Committing the #4 candidate 5 times on 2-symbol keys (< PICK_MIN_SYMBOLS)
        must promote it to #1 via uni/bi/recent online learning."""
        for key_str in ("ㄕㄐ", "ㄐㄉ", "ㄓㄉ"):
            pers = eg.PersonalModel(NO_FILE)
            eng = self._new_engine(pers)
            keys = list(key_str)
            eng.set_context("")
            r0, _ = eng.rank(keys)
            self.assertGreaterEqual(len(r0), 4, f"Need >=4 cands for {key_str}")
            target = r0[3]
            for _ in range(5):
                eng.set_context("")
                eng.commit(target)
            eng.set_context("")
            r5, _ = eng.rank(keys)
            self.assertEqual(
                r5[0], target,
                f"2-key online learning failed for {key_str}: {target} stuck at rank {r5.index(target)+1 if target in r5 else -1}",
            )

    def test_on_screen_text_lifts_candidate(self):
        """Words appearing in set_screen_text must strictly raise score and lift rank."""
        pers = eg.PersonalModel(NO_FILE)
        eng = self._new_engine(pers)
        keys = list("ㄕㄐ")
        eng.set_context("")
        eng.set_screen_text("")
        r0, _ = eng.rank(keys)
        target = r0[3]
        eng.set_screen_text(f"{target} {target} {target}")
        eng.set_context("")
        r1, _ = eng.rank(keys)
        self.assertLess(
            r1.index(target), r0.index(target),
            f"set_screen_text did not lift {target}: before={r0.index(target)+1}, after={r1.index(target)+1}",
        )

    def test_pick_bonus_preserved(self):
        """Explicit user pick on >=3-symbol keys must match or beat v0.2 rank."""
        pers = eg.PersonalModel(NO_FILE)
        eng = self._new_engine(pers)
        keys = list("ㄓㄜㄍ")
        eng.set_context("")
        r0, _ = eng.rank(keys)
        probe = r0[1]
        for step in (1, 2):
            pers.learn_pick("ㄓㄜㄍ", probe)
            tuning.V03_RANKING = False
            eng.set_context("")
            r_v02, _ = eng.rank(keys)
            tuning.V03_RANKING = True
            eng.set_context("")
            r_v03, _ = eng.rank(keys)
            self.assertLessEqual(
                r_v03.index(probe), r_v02.index(probe),
                f"{step}x PICK_BONUS regressed vs v0.2: v0.2={r_v02.index(probe)+1}, v0.3={r_v03.index(probe)+1}",
            )


class TestV03RankerSynthetic(_V03BehaviorMixin, unittest.TestCase):
    """Self-contained CI test suite: requires no downloaded lexicon or LM weights."""

    @classmethod
    def setUpClass(cls):
        cls._orig_v03 = tuning.V03_RANKING
        tuning.V03_RANKING = True
        cls._tmp = tempfile.TemporaryDirectory()
        cls._lex_dir = os.path.join(cls._tmp.name, "mcbopomofo")
        cls._no_modern = os.path.join(cls._tmp.name, "no_modern")
        _write_v03_synthetic_lexicon(cls._lex_dir)
        cls._stub_lm = _StubLM()

    @classmethod
    def tearDownClass(cls):
        tuning.V03_RANKING = cls._orig_v03
        cls._tmp.cleanup()

    def setUp(self):
        tuning.V03_RANKING = True

    def _new_engine(self, personal):
        with (
            mock.patch.multiple(eg_lexicon, LEXICON=self._lex_dir, MODERN=self._no_modern),
            mock.patch.object(eg_core, "MESSAGES", NO_FILE),
        ):
            eng = eg.Engine(personal, use_lm=False, ngram_fusion=False)
        eng.attach_lm(self._stub_lm)
        return eng

    def test_a0615_copy_trie_discovers_on_screen_span(self):
        eng = self._new_engine(eg.PersonalModel(NO_FILE))
        eng.set_screen_text("正在執行知音測試流程")
        cands, _ = eng.rank(list("ㄓㄧㄘㄕ"))
        self.assertIn("知音測試", cands)


def _has_real_data_and_lm():
    has_lex = os.path.isfile(os.path.join(eg.LEXICON, "BPMFBase.txt"))
    has_lm = os.path.isdir(eg.MLX_MODEL) or os.path.isfile(eg.GGUF_MODEL)
    return has_lex and has_lm


@unittest.skipUnless(_has_real_data_and_lm(), "real lexicon and quantized LM not present")
class TestV03RankerRealLM(_V03BehaviorMixin, unittest.TestCase):
    """End-to-end tests against real McBopomofo + PTT n-gram + quantized Motif 0.1B."""

    @classmethod
    def setUpClass(cls):
        cls._orig_v03 = tuning.V03_RANKING
        tuning.V03_RANKING = True
        base = eg.Engine(eg.PersonalModel(NO_FILE), use_lm=True)
        if base.lm is not None and base.lm.has_tree_kernel():
            base.lm.warmup_tree()
        cls._lm = base.lm
        cls._ngram = base.load_ngram()

    @classmethod
    def tearDownClass(cls):
        tuning.V03_RANKING = cls._orig_v03

    def setUp(self):
        tuning.V03_RANKING = True

    def _new_engine(self, personal):
        eng = eg.Engine(personal, use_lm=False)
        eng.attach_lm(self._lm)
        eng.attach_ngram(self._ngram)
        return eng


if __name__ == "__main__":
    unittest.main()
