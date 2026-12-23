"""English inside Chinese: which words are the user's terms, and a word list."""

import collections
import hashlib
import json
import os
import re

import collision_stats as cs

from . import tuning

ENGLISH_WORD = re.compile(r"[A-Za-z][A-Za-z0-9]*")
# Common English function words: never terms, even beside Chinese text.
ENGLISH_STOPWORDS = frozenset(
    "a an and are as at be but by can do for from had has have he her his i if in "
    "into is it its me my no not of on or our she so than that the their them then "
    "there these they this to too us was we were what when which who will with you your"
    .split()
)
_SPACES = " \t\u3000"
OCCURRENCE_HASH = re.compile(r"[0-9a-f]{16}")  # what occurrence_key returns
ENGLISH_DICT_PATH = "/usr/share/dict/words"
# Modern dev/tool words missing from /usr/share/dict/words (alpha, len >= 3).
DEV_ENGLISH_WORDS = frozenset(
    "api bash claude cli conda diff docker ecpay gguf git github gitlab gui http "
    "https json jwt linux llm lora macos mcp mlx npm npx nvim oauth orm pip pnpm "
    "puml repo sdk sql ssh tls toml uri url venv vim vscode yaml zsh"
    .split()
)


def english_terms(text):
    """English words in text that read as terms inside Chinese, as regex matches.

    A term sits right next to a Chinese character (spaces between allowed) on
    at least one side, like Rust in 「我用 Rust 寫」; words inside an English
    sentence are not terms. Stopwords and over-long tokens are left out.
    """
    for m in ENGLISH_WORD.finditer(text):
        word = m.group()
        if not 2 <= len(word) <= tuning.ENGLISH_MAX_LEN or word.lower() in ENGLISH_STOPWORDS:
            continue
        before = text[: m.start()].rstrip(_SPACES)[-1:]
        after = text[m.end():].lstrip(_SPACES)[:1]
        if (before and cs.is_cjk(before)) or (after and cs.is_cjk(after)):
            yield m


def load_english(messages_path):
    """The user's own English terms (english_vocabulary) in the messages at
    `messages_path`; none if there are none."""
    if not messages_path or not os.path.exists(messages_path):
        return {}
    with open(messages_path, encoding="utf-8") as f:
        return english_vocabulary(json.loads(line)["text"] for line in f)


def english_vocabulary(texts):
    """{lowercase: form to insert}: the terms (see english_terms) written at
    least twice in `texts` (rust, kernel, DMA), in the casing used most; not
    general English, which this input method is not for."""
    forms = collections.defaultdict(collections.Counter)
    for text in texts:
        for m in english_terms(text):
            forms[m.group().lower()][m.group()] += 1
    return {low: counts.most_common(1)[0][0] for low, counts in forms.items() if sum(counts.values()) >= 2}


_english_dict_cache: dict[str, frozenset[str]] = {}


def load_english_dict(path=None):
    """Cached frozenset of lowercase 3+ letter ASCII English words for
    forgotten-mode fallback, combining the system wordlist with dev terms."""
    dict_path = ENGLISH_DICT_PATH if path is None else str(path)
    cached = _english_dict_cache.get(dict_path)
    if cached is not None:
        return cached
    words = set(DEV_ENGLISH_WORDS)
    try:
        with open(dict_path, encoding="utf-8", errors="ignore") as f:
            for line in f:
                w = line.strip().lower()
                if len(w) >= 3 and w.isascii() and w.isalpha():
                    words.add(w)
    except OSError:
        pass
    frozen = frozenset(words)
    _english_dict_cache[dict_path] = frozen
    return frozen


def occurrence_key(text):
    """What an English term's occurrence is remembered by: a hash of it and
    the characters before it, so the synced counts file holds no text."""
    return hashlib.sha256(text.encode()).hexdigest()[:16]


def looks_like_term(word):
    """A word that reads as a name inside English text: a capital or digit
    past its first letter (PyTorch, MLX, Qwen3), not just a sentence's
    capital (Use)."""
    return any(c.isupper() or c.isdigit() for c in word[1:])
