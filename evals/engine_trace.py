#!/usr/bin/env python3
"""Record everything the engine answers over a fixed script of typing, and
compare two recordings: for changes that must not change a single ranking
(moving code, caching, another backend of the same model).

The script (seeded) types words of UD Chinese GSD sentences key by key in
several styles (whole syllables, first symbols, mixed, with tones, with two
keys swapped, English words, random symbols), in contexts with and without
text after the cursor, and does what the daemon and the user do between
keys: precomputing, commits, picks, punctuation, English, undo, deletions in
the app, copied text, another machine's counts arriving. After each step it
records the whole ranking, every candidate's cost, and the engine's context
and learned counts.

  .venv/bin/python evals/engine_trace.py record before.jsonl
  (change the engine)
  .venv/bin/python evals/engine_trace.py record after.jsonl
  .venv/bin/python evals/engine_trace.py compare before.jsonl after.jsonl

Record both on the same machine: the LM's scores differ in their last bits
between GPUs. --override sets constants of engine/tuning.py and Engine's keyword
arguments, as in evals/typing_eval.py.
"""

import argparse
import hashlib
import json
import os
import random
import re
import statistics
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [os.path.join(os.path.dirname(HERE), "zhiyin"), HERE]
import context_eval as ce  # noqa: E402
import engine as eg  # noqa: E402
from typing_eval import parse_overrides  # noqa: E402

GSD = os.path.join(eg.DATA, "ud_gsd", "zh_gsd-ud-dev.conllu")
SHOWN = 12  # candidates written out per step, for reading a difference; the rest as a hash


def digest(value):
    return hashlib.sha256(json.dumps(value, ensure_ascii=False, sort_keys=True).encode()).hexdigest()[:16]


def keys_of(engine, word, style, rng):
    """`word` as typed in `style`, or None if the lexicon has no reading."""
    readings = engine.readings.get(word)
    if not readings:
        return None
    keys = []
    for i, syl in enumerate(rng.choice(readings)):
        plain = [s for s in syl if s not in eg.TONE_SYMBOLS]
        whole = {
            "full": True, "toned": True, "first": False, "butlast": i < len(word) - 1,
        }.get(style, rng.random() < 0.5)
        if not whole:
            keys.append(plain[0])
        elif style == "toned" or (style == "mixed toned" and rng.random() < 0.5):
            keys += list(syl)
        else:
            keys += plain
    if style == "swapped" and len(keys) > 1:
        i = rng.randrange(len(keys) - 1)
        keys[i], keys[i + 1] = keys[i + 1], keys[i]
    return keys


STYLES = ("full", "first", "butlast", "mixed", "toned", "mixed toned", "swapped")


def record(args):
    for name, value in args.override.get("const", {}).items():
        setattr(eg.tuning, name, value)
    engine = eg.Engine(eg.PersonalModel(os.devnull + ".none"), **args.override.get("engine", {}))
    engine.english = {"rust": "Rust", "dma": "DMA", "md": "md"}  # not the user's own
    rng = random.Random(args.seed)
    sentences = ["".join(form for form, _ in s) for s in ce.read_conllu(GSD)]
    sentences = [s for s in sentences if len(s) >= 12]
    words = sorted(w for w in engine.readings if len(w) <= 4 and eg.is_traditional(w))
    toneless = sorted({s for s in eg.KEY_OF if s not in eg.TONE_SYMBOLS})
    out = open(args.file, "w", encoding="utf-8")
    latencies = []

    def write(op, **fields):
        out.write(json.dumps({
            "op": op, **fields, "context": digest(engine.context), "prev": engine.prev, "after": engine.after,
            "history": len(engine.history), "counts": digest(engine.personal.own.to_json()),
        }, ensure_ascii=False) + "\n")

    def type_keys(keys):
        """Rank each longer prefix of `keys`, precomputing between them as
        the daemon does (or not, when the next key comes at once)."""
        ranked = []
        for n in range(1, len(keys) + 1):
            ranked, timing = engine.rank(keys[:n])
            latencies.append(timing["total"])
            costs = engine.candidates(keys[:n])
            write("rank", keys="".join(keys[:n]), scored=timing["scored"], top=ranked[:SHOWN],
                  ranking=digest(ranked), costs=digest(list(costs.items())),
                  pieces=digest({w: list(p) for w, p in engine.pieces.items()}))
            if rng.random() < 0.7:
                if n == 1:
                    engine.precompute_for_symbol(keys[0])
                else:
                    engine.precompute_for_candidates(ranked[:16])
        return ranked

    for _ in range(args.cases):
        sentence = rng.choice(sentences)
        cut = rng.randrange(len(sentence) - 6)
        after = rng.choice([None, "", sentence[cut + 4:cut + 14]])
        before = rng.choice(["", sentence[:cut], sentence[:cut] + " Rust ", "".join(rng.sample(sentences, 6))[-300:]])
        engine.observe_context(before)
        write("set_context", back=engine.set_context(before, after=after, deleted=0))
        if rng.random() < 0.2:
            engine.boost_text(rng.choice(sentences))
        run = "".join(re.findall("[\u4e00-\u9fff]+", sentence[cut:]))
        targets = [rng.choice(words), rng.choice(words)] + [run[:2], run[2:5], run[5:9]]
        for target in rng.sample(targets, 3):
            style = rng.choice(STYLES)
            pieces = [target] if target in engine.readings else list(target)
            typed = [keys_of(engine, piece, style, rng) for piece in pieces]
            keys = [k for piece in typed if piece for k in piece]
            kind = rng.random()
            if kind < 0.06:
                keys = [eg.DACHEN[c] for c in rng.choice(["rust", "dma", "md", "python", "kernel", "git"])]
            elif kind < 0.12:
                keys = rng.choices(toneless, k=rng.randint(1, 7))
            if not keys:
                continue
            if rng.random() < 0.5:
                engine.precompute_after_context()
            ranked = type_keys(keys[:14])
            action = rng.random()
            if ranked and action < 0.75:
                word = target if target in ranked else ranked[min(rng.randrange(6), len(ranked) - 1)]
                engine.commit(word, symbols="".join(keys) if ranked[0] != word else None)
                write("commit", word=word)
            elif action < 0.85:
                engine.commit_text(rng.choice("，。？"))
                write("commit_text")
            elif action < 0.9:
                engine.commit_english(rng.choice(["Rust", "use the MLX backend", "kernel"]))
                write("commit_english")
            chance = rng.random()
            if chance < 0.12:
                write("undo", back=engine.undo())
            elif chance < 0.24 and engine.history and engine.context:
                gone = len(engine.history[-1].text)
                write("deleted", back=engine.set_context(engine.context[:-gone], after=after, deleted=1))
            elif chance < 0.3:
                engine.personal.learn(rng.choice(words) + rng.choice(words), None)  # as another machine's
                engine.counts_changed()
                write("counts_changed")
    out.close()
    q = statistics.quantiles(latencies, n=20)
    print(f"{len(latencies)} keys, median {statistics.median(latencies):.1f} ms, p95 {q[-1]:.1f} ms -> {args.file}")


def compare(args):
    with open(args.before, encoding="utf-8") as a, open(args.after, encoding="utf-8") as b:
        before, after = a.read().splitlines(), b.read().splitlines()
    if len(before) != len(after):
        print(f"{len(before)} steps against {len(after)}")
    differ = [i for i, (x, y) in enumerate(zip(before, after)) if x != y]
    for i in differ[: args.show]:
        x, y = json.loads(before[i]), json.loads(after[i])
        print(f"step {i + 1}: {x['op']} {x.get('keys', '')}")
        for field in sorted(set(x) | set(y)):
            if x.get(field) != y.get(field):
                print(f"  {field}: {x.get(field)}\n  {' ' * len(field)}  {y.get(field)}")
    print(f"{len(before)} steps, {len(differ)} differ")
    return 1 if differ or len(before) != len(after) else 0


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = ap.add_subparsers(dest="command", required=True)
    rec = sub.add_parser("record")
    rec.add_argument("file")
    rec.add_argument("--cases", type=int, default=150)
    rec.add_argument("--seed", type=int, default=0)
    rec.add_argument("--override", type=parse_overrides, default={}, metavar="JSON",
                     help='e.g. {"const": {"LM_BEAM_ABBREVIATED": 16}, "engine": {"exact_top": null}}')
    cmp_ = sub.add_parser("compare")
    cmp_.add_argument("before")
    cmp_.add_argument("after")
    cmp_.add_argument("--show", type=int, default=5, help="differences to print")
    args = ap.parse_args()
    sys.exit(record(args) if args.command == "record" else compare(args))


if __name__ == "__main__":
    main()
