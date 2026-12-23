#!/usr/bin/env python3
"""Collect the user's own typed messages from local Claude transcripts.

Sources (all local, nothing leaves the machine):
  ~/.claude/history.jsonl                    prompt history ("display" field)
  ~/.claude/projects/*/*.jsonl               Claude Code / desktop Code sessions
  ~/Library/Application Support/Claude/local-agent-mode-sessions/**/*.jsonl

Only text the user typed is kept: tool results, system reminders, pasted
blocks, slash-command wrappers, meta and sidechain (subagent) messages are
dropped, as are messages over MAX_CHARS (pasted material). Messages with fewer than two CJK characters are skipped and exact
duplicates are removed. Output: JSONL with {"ts": epoch_ms, "text": ...},
sorted by time. With --with-replies also "reply": the end of what Claude said
right before the message, which the user had on the screen
(evals/personal_loo.py).

Usage: python3 -I tools/extract_personal.py --out data/personal/messages.jsonl [--with-replies]
"""

import argparse
import glob
import json
import os
import re
import sys
from datetime import datetime

HOME = os.path.expanduser("~")
TAG_BLOCK = re.compile(r"<([A-Za-z][\w-]*)(\s[^>]*)?>.*?</\1(\s[^>]*)?>", re.S)
MAX_CHARS = 800  # longer messages are almost always pasted material
REPLY_CHARS = 1400  # about a screenful (SCREEN_CHARS in zhiyin/engine/tuning.py)
PLACEHOLDER = re.compile(r"\[(Pasted text|Image|Pasted image)[^\]]*\]")
CJK = re.compile(r"[㐀-鿿豈-﫿]")
AUTOMATED_PREFIXES = (
    "This session is being continued",
    "Caveat:",
    "[Request interrupted",
)


def clean(text):
    text = TAG_BLOCK.sub("", text)
    text = PLACEHOLDER.sub("", text)
    return text.strip()


def parse_ts(value):
    if isinstance(value, (int, float)):
        return int(value)
    if isinstance(value, str):
        try:
            return int(datetime.fromisoformat(value.replace("Z", "+00:00")).timestamp() * 1000)
        except ValueError:
            return 0
    return 0


def from_history(path):
    with open(path, encoding="utf-8") as f:
        for line in f:
            try:
                d = json.loads(line)
            except json.JSONDecodeError:
                continue
            text = d.get("display")
            if isinstance(text, str) and not text.startswith("/"):
                yield parse_ts(d.get("timestamp")), text, ""


def from_transcript(path):
    said = ""  # by Claude since the user's last message
    with open(path, encoding="utf-8") as f:
        for line in f:
            try:
                d = json.loads(line)
            except json.JSONDecodeError:
                continue
            if d.get("type") not in ("user", "assistant") or d.get("isMeta") or d.get("isSidechain"):
                continue
            msg = d.get("message")
            if not isinstance(msg, dict) or msg.get("role") != d["type"]:
                continue
            content = msg.get("content")
            if isinstance(content, str):
                parts = [content]
            elif isinstance(content, list):
                # Any tool_result means this record is tool output, not typing.
                if any(isinstance(b, dict) and b.get("type") == "tool_result" for b in content):
                    continue
                parts = [
                    b.get("text", "")
                    for b in content
                    if isinstance(b, dict) and b.get("type") == "text"
                ]
            else:
                continue
            if d["type"] == "assistant":
                said = "\n".join([said, *parts])[-REPLY_CHARS:].lstrip("\n")
                continue
            for text in parts:
                yield parse_ts(d.get("timestamp")), text, said
            said = ""


def transcript_paths():
    roots = [
        os.path.join(HOME, ".claude", "projects"),
        os.path.join(HOME, "Library", "Application Support", "Claude", "local-agent-mode-sessions"),
    ]
    for root in roots:
        for path in glob.glob(os.path.join(root, "**", "*.jsonl"), recursive=True):
            if "/subagents/" in path or os.path.basename(path) == "audit.jsonl":
                continue
            yield path


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--out", required=True)
    ap.add_argument("--with-replies", action="store_true", help="also what Claude said before each message")
    args = ap.parse_args()
    os.umask(0o077)  # the output holds the user's own messages: owner-only

    seen = {}  # text -> (when it was first typed, the reply before it)
    counts = {"history": 0, "transcripts": 0}
    sources = [("history", p) for p in [os.path.join(HOME, ".claude", "history.jsonl")] if os.path.exists(p)]
    sources += [("transcripts", p) for p in transcript_paths()]
    for kind, path in sources:
        reader = from_history if kind == "history" else from_transcript
        for ts, raw, reply in reader(path):
            if raw.lstrip().startswith(AUTOMATED_PREFIXES):
                continue
            text = clean(raw)
            if len(CJK.findall(text)) < 2 or len(text) > MAX_CHARS:
                continue
            if text not in seen:
                counts[kind] += 1
                seen[text] = ts, reply
            else:  # the history has the same message without what came before it
                first, known = seen[text]
                seen[text] = min(ts or first, first), known or reply

    rows = sorted(seen.items(), key=lambda kv: kv[1][0])
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), mode=0o700, exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as f:
        for text, (ts, reply) in rows:
            row = {"ts": ts, "text": text, **({"reply": reply} if args.with_replies else {})}
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    chars = sum(len(CJK.findall(t)) for t, _ in rows)
    print(
        f"{len(rows)} 則訊息（history {counts['history']}、transcripts 新增 {counts['transcripts']}），"
        f"共 {chars} 個中文字 → {args.out}",
        file=sys.stderr,
    )


if __name__ == "__main__":
    main()
