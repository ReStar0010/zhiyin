#!/usr/bin/env python3
"""Type the README demo's scenes into the engine and save what it ranks.

Each scene is typed one key at a time, as the input method does: after every
key the engine ranks the Zhuyin typed so far, and the first page of
candidates is saved with the page count the macOS panel would show. demo.html
replays the file; the candidates are the engine's own, only the window around
them is drawn for the video.

The engine starts with no personal counts and none of the user's messages,
so the demo shows what a fresh install ranks.

Usage: .venv/bin/python tools/demo/trace.py [--out tools/demo/trace.json]
"""

import argparse
import json
import math
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, os.path.join(ROOT, "zhiyin"))
sys.path.insert(0, os.path.join(ROOT, "evals"))
import engine as eg  # noqa: E402
import engine.core as engine_core  # noqa: E402
from engine.zhuyin import DACHEN, KEY_OF  # noqa: E402
import typing_eval as te  # noqa: E402

PAGE = te.PAGE  # candidates per page in the macOS panel (pageSize in InputController.swift)
SERVER_MAX_CANDIDATES = 400  # what ime/server.py sends the panel (MAX_CANDIDATES): its pages end there
NO_FILE = os.devnull + ".none"  # a path that never exists: start empty, read nothing
VERSION = os.path.join(ROOT, "release", "VERSION")

# (caption, text before the cursor, what is typed, how it is typed).
# Chinese scenes name a target and one of typing_eval's styles; English
# scenes give the keys themselves, typed with the input method still in
# Zhuyin mode.
SCENES = [
    {"caption": "每個字只打第一個注音", "context": "", "target": "我不知道", "style": "first"},
    {"caption": "依前文排序", "context": "明天晚上要不要一起", "target": "去看電影", "style": "first"},
    {"caption": "整句打完一次送出（不打聲調）", "context": "", "target": "這個輸入法真的很好用", "style": "full"},
    {"caption": "不用切換，直接打英文", "context": "", "keys": "i dont know", "target": "I don't know"},
    {"caption": "指令也行", "context": "", "keys": "git commit -m", "target": "git commit -m"},
]


def scene_symbols(scene, lexicon):
    """The Zhuyin symbols the scene types, in order."""
    if "keys" in scene:
        return [DACHEN[key] for key in scene["keys"]]
    reading = lexicon.fair_reading(lexicon.segment(scene["target"]))
    if reading is None:
        sys.exit(f"no reading for {scene['target']}")
    return te.STYLES[scene["style"]](reading)


def lm_name():
    """The LM the engine ranks with, by file name, as load_lm picks it."""
    if eg.lm_backend() == "llama":
        return "llama " + os.path.basename(eg.gguf_model())
    if os.path.isdir(eg.MLX_MODEL):
        return "mlx " + os.path.basename(eg.MLX_MODEL)
    return "mlx " + eg.LM_ID


def type_scene(engine, scene, symbols):
    """The scene's keystrokes: each key, the symbols so far, and the first page."""
    te.start_typing(engine, scene["context"], None)
    steps = []
    for k in range(1, len(symbols) + 1):
        ranked, timing = engine.rank(symbols[:k])
        steps.append({
            "key": KEY_OF[symbols[k - 1]],
            "symbols": "".join(symbols[:k]),
            "page": ranked[:PAGE],
            "pages": max(1, math.ceil(min(len(ranked), SERVER_MAX_CANDIDATES) / PAGE)),
            "ms": round(timing["total"], 1),
        })
    # The video commits the first candidate with Enter, as the input method
    # does; a scene is only true if that is its target.
    if not ranked or ranked[0] != scene["target"]:
        first = ranked[0] if ranked else None
        sys.exit(f"after its last key {scene['target']!r} is not the first candidate (it is {first!r})")
    return steps


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--out", default=os.path.join(HERE, "trace.json"))
    args = ap.parse_args()
    with open(VERSION, encoding="utf-8") as f:
        version = f.read().strip()

    # Engine.__init__ learns the user's English terms from their own messages,
    # the file engine.core.MESSAGES names; point it, and the counts, at nothing.
    engine_core.MESSAGES = NO_FILE
    lexicon = te.Lexicon()
    engine = eg.Engine(eg.PersonalModel(NO_FILE))

    scenes = []
    for scene in SCENES:
        steps = type_scene(engine, scene, scene_symbols(scene, lexicon))
        scenes.append({**scene, "steps": steps})
        last = steps[-1]
        print(f"{scene['target']}: {len(steps)} keys, last key {last['ms']} ms, page {last['page']}")
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump({"version": version, "lm": lm_name(), "scenes": scenes}, f, ensure_ascii=False, indent=1)
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
