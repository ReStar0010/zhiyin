#!/usr/bin/env python3
"""How well the engine ranks what the user really types, by their own counts.

Draws words and phrases from the learned counts (the installed input
method's, on every synced machine) as often as they were committed, takes one
use of each out of the counts, types it again and looks where it ranks: leave
one out. The counts keep no text, so the only context is the previous word,
where the counts have one; real typing has more, and ranks better. Words
picked before for the same keys get no bonus, as most picks were made for
these very uses.

With --messages (tools/extract_personal.py's output) the words are drawn from
the user's messages instead, each after the text before it in its message and
the words of the messages before (engine/recent.py), and if collected
--with-replies, with what the message answers on the screen
(engine/on_screen.py): as in real typing. Text that an earlier message or the
reply already has, which may have been pasted, is left out.

  .venv/bin/python evals/personal_loo.py
  .venv/bin/python evals/personal_loo.py --messages data/personal/messages.jsonl --part newer
  .venv/bin/python evals/personal_loo.py --override '{"const": {"NGRAM_WEIGHT": 0.45}, "engine": {"top_k": 80}}'

With --override (constants of engine/tuning.py, Engine's keyword arguments, as
evals/typing_eval.py takes them) it ranks the same cases again with an engine
made so, and counts those moved into first place and out of it. The counts are
only read. It prints numbers alone, unless --examples asks for the words
missed: those are the user's writing.
"""

import argparse
import collections
import gc
import itertools
import json
import os
import random
import statistics
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [os.path.join(os.path.dirname(HERE), "zhiyin"), HERE]
import collision_stats as cs  # noqa: E402
import engine as eg  # noqa: E402
from engine.recent import RecentWords  # noqa: E402
from typing_eval import STYLES, Lexicon, parse_overrides, sign_test  # noqa: E402

PAGE = 9
FIRST_WORD = 0.2  # share of words typed with no previous word, though the counts have one

OLDER = 0.55  # share of the messages that --part older draws from
MESSAGES_BEFORE = 40  # how many earlier messages' words and text count as recent
PASTED_CHARS = 8  # so many characters found in an earlier message were pasted

# prev: the word before it; context: all the text before it that the front end
# would send; recent: the words typed before it, here and in earlier messages;
# screen: what the user was answering.
Case = collections.namedtuple("Case", "kind text prev context recent screen", defaults=("", (), ""))


def draw(engine, n, seed):
    """n Cases, each word (2+ characters) and phrase as often as committed."""
    lexicon, uni = engine.lexicon, engine.personal.uni
    phrases = {w: c for w, c in uni.items() if lexicon.is_phrase(w)}
    as_piece = collections.Counter()  # a phrase counts its pieces too
    for phrase, count in phrases.items():
        for piece in lexicon.cut(phrase):
            as_piece[piece] += count
    words = {
        w: c - as_piece[w] for w, c in uni.items()
        if w in lexicon.readings and len(w) >= 2 and all(map(cs.is_cjk, w)) and c > as_piece[w]
    }
    before = collections.defaultdict(dict)
    for (prev, word), count in engine.personal.bi.items():
        before[word][prev] = count
    pool = [("phrase", *item) for item in sorted(phrases.items())] + [("word", *item) for item in sorted(words.items())]
    if not pool:
        sys.exit("the counts have no words yet")
    rng = random.Random(seed)
    cases = []
    for kind, text, _ in rng.choices(pool, weights=[count for _, _, count in pool], k=n):
        prev = None
        if kind == "word" and before[text] and rng.random() >= FIRST_WORD:
            prevs = sorted(before[text].items())
            prev = rng.choices([p for p, _ in prevs], weights=[c for _, c in prevs])[0]
        cases.append(Case(kind, text, prev, prev or ""))
    return cases


def draw_from_messages(path, part, shortest, n, seed):
    """n Cases, words of `shortest`+ characters in the messages of `path`;
    `part`: "older" or "newer" for those of one part of them, or "all"."""
    lexicon = Lexicon()
    with open(path, encoding="utf-8") as f:
        messages = [json.loads(line) for line in f]
    texts = [message["text"] for message in messages]
    words = [lexicon.words(text) for text in texts]
    split = int(OLDER * len(texts))
    chosen = {"older": range(1, split), "newer": range(split, len(texts)), "all": range(1, len(texts))}[part]
    before = {i: range(max(0, i - MESSAGES_BEFORE), i) for i in chosen}
    replies = [message.get("reply", "") for message in messages]
    found = []  # (message, which of its words, where that starts)
    for i in chosen:
        earlier_text = "\0".join([texts[j] for j in before[i]] + [replies[i]])
        starts = itertools.accumulate(map(len, words[i]), initial=0)
        for k, (word, start) in enumerate(zip(words[i], starts)):
            if (len(word) < shortest or word not in lexicon.readings or not all(map(cs.is_cjk, word))
                    or not eg.is_traditional(word) or pasted(texts[i], start, start + len(word), earlier_text)):
                continue
            found.append((i, k, start))
    if not found:
        sys.exit(f"{path} has too few messages: nothing to draw from")
    cases = []
    for i, k, start in random.Random(seed).sample(found, min(n, len(found))):
        context = texts[i][:start][-eg.tuning.CLIENT_CONTEXT_CHARS:]
        recent = [w for j in before[i] for w in words[j]] + words[i][:k]
        cases.append(Case("word", words[i][k], lexicon.last_word(context), context, recent, replies[i]))
    return cases


def pasted(text, start, end, earlier):
    """Whether text[start:end] lies in PASTED_CHARS characters that `earlier` has too."""
    first, last = max(0, end - PASTED_CHARS), min(start, len(text) - PASTED_CHARS)
    return any(text[i:i + PASTED_CHARS] in earlier for i in range(first, last + 1))


class LeftOut:
    """While entered, the counts are without one use of `case`."""

    def __init__(self, engine, case):
        self.lexicon, self.personal, self.text = engine.lexicon, engine.personal, case.text
        self.pieces = self.lexicon.cut(case.text)
        self.was_phrase = self.lexicon.is_phrase(case.text)
        # What its commit taught (Session.commit), as far as the counts have it.
        taught = list(zip(self.pieces, (case.prev,) + self.pieces[:-1]))
        if len(self.pieces) > 1:
            taught.append((case.text, None))
        self.uses = []
        removed = collections.Counter()  # by the uses so far, of each word and pair
        for word, prev in taught:
            if self.personal.uni[word] <= removed[word]:
                continue
            if prev and self.personal.bi[(prev, word)] <= removed[prev, word]:
                prev = None
            removed[word] += 1
            removed[prev, word] += 1
            self.uses.append((word, prev))

    def __enter__(self):
        for word, prev in self.uses:
            self.personal.learn(word, prev, sign=-1)
        if self.was_phrase and self.personal.uni[self.text] <= 0:
            self.lexicon.remove_phrase(self.text)
        self.lexicon.counts_changed(self.pieces + (self.text,))

    def __exit__(self, *exc):
        if self.was_phrase and not self.lexicon.is_phrase(self.text):
            self.lexicon.add_phrase(self.text, self.pieces)
        for word, prev in self.uses:
            self.personal.learn(word, prev)
        self.lexicon.counts_changed(self.pieces + (self.text,))


def reading_of(engine, text):
    """The syllables `text` is typed as: each piece's commonest reading."""
    syllables = []
    for piece in engine.lexicon.cut(text):
        alone = eg.tuning.STANDALONE_READINGS.get(piece)
        syllables += alone[:1] if alone else engine.lexicon.readings_by_use(piece)[0]
    return syllables


def rank_case(engine, case, keys):
    """The rank of the case's text (None: no candidate), what came first, and
    the time in ms."""
    engine.set_context("")
    engine.set_context(case.context)
    engine.session.recent = RecentWords(case.recent)
    engine.set_screen_text(case.screen)
    engine.forget_scores()
    engine.prev = case.prev
    ranked, timing = engine.rank(keys)
    return ranked.index(case.text) if case.text in ranked else None, ranked[0] if ranked else "", timing["total"]


def rank_all(engine, cases, typed):
    """{style: rank_case()'s answer for each of `cases`}, their keys as `typed`
    has them per style."""
    results = {}
    for style, all_keys in typed.items():
        results[style] = []
        for case, keys in zip(cases, all_keys):
            with LeftOut(engine, case):
                results[style].append(rank_case(engine, case, keys))
    return results


def summary(name, results):
    ranks = [rank for rank, _, _ in results]
    first = sum(rank == 0 for rank in ranks)
    page = sum(rank is not None and rank < PAGE for rank in ranks)
    ms = statistics.median(ms for _, _, ms in results)
    return f"  {name:8} first {100 * first / len(ranks):5.1f}%  first {PAGE} {100 * page / len(ranks):5.1f}%  {ms:.0f} ms"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--cases", type=int, default=800)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--messages", metavar="FILE", help="draw from these messages, not from the counts")
    ap.add_argument("--part", choices=("older", "newer", "all"), default="all", help="which of the messages")
    ap.add_argument("--shortest", type=int, default=2, help="characters of the shortest words drawn from messages")
    ap.add_argument("--styles", default="butlast,full", help=f"of {', '.join(STYLES)} (default: %(default)s)")
    ap.add_argument("--override", type=parse_overrides, default={}, metavar="JSON",
                    help="also rank with these settings, and compare")
    ap.add_argument("--examples", type=int, default=0, metavar="N", help="also print N words missed, per style")
    args = ap.parse_args()

    path, shared, _ = eg.storage()
    if not os.path.exists(path):
        sys.exit(f"{path} missing: nothing learned on this machine yet")
    # Read once: the input method may save new counts while this runs.
    personal = eg.PersonalModel(path, shared_dir=shared)  # never saved
    personal.picks.clear()
    engine = eg.Engine(personal)
    if args.messages:
        cases = draw_from_messages(args.messages, args.part, args.shortest, args.cases, args.seed)
    else:
        cases = draw(engine, args.cases, args.seed)
    print(f"{len(cases)} cases (seed {args.seed}), {sum(case.kind == 'phrase' for case in cases)} of them phrases")
    readings = [reading_of(engine, case.text) for case in cases]
    typed = {style: [STYLES[style](reading) for reading in readings] for style in args.styles.split(",")}
    versions = {"now": rank_all(engine, cases, typed)}
    if args.override:
        del engine
        gc.collect()  # one LM in memory at a time
        for name, value in args.override.get("const", {}).items():
            setattr(eg.tuning, name, value)
        engine = eg.Engine(personal, **args.override.get("engine", {}))
        versions["changed"] = rank_all(engine, cases, typed)

    for style in typed:
        print(style)
        for version, results in versions.items():
            print(summary(version, results[style]))
        if args.override:
            pairs = [
                (old[0] == 0, new[0] == 0)
                for old, new in zip(versions["now"][style], versions["changed"][style])
            ]
            fixed, broken = pairs.count((False, True)), pairs.count((True, False))
            print(f"  {fixed} moved into first place, {broken} out of it (sign test p = {sign_test(fixed, broken):.2g})")
        latest = list(versions.values())[-1][style]
        missed = [(case, found) for case, found in zip(cases, latest) if found[0] != 0]
        for case, (rank, first, _) in missed[:args.examples]:
            place = "no candidate" if rank is None else f"#{rank + 1}"
            print(f"    {case.context[-12:]}[{case.text}] {place}, after {first}")


if __name__ == "__main__":
    main()
