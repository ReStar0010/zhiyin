"""What the user wrote so far in the current place: the text before the
cursor, each commit in it and what it taught, so it can be taken back."""

import collections
import re
import time

import collision_stats as cs

from . import tuning
from .english import ENGLISH_WORD, english_terms, looks_like_term, occurrence_key
from .recent import RecentWords

_INVISIBLE = re.compile(r"[\ufeff\u200b\u200c\u200d\u2060]")


class HistoryEntry(
    collections.namedtuple(
        "HistoryEntry", "text prev learned english pick committed_at", defaults=(None, None)
    )
):
    """One piece of the context: its text, the previous word before it, the
    (word, prev) pairs it taught, the English terms it counted (a tuple), the
    (symbols, word) pick it recorded, if any, and when it was committed
    (time.monotonic(); None for text the input method did not commit)."""


class Session:
    """context: the text before the cursor, as the LM was fed it.
    prev: the word right before the cursor, or None after anything else.
    after: the Chinese text right after the cursor (set_after).
    recent: the words committed last, which outlive the context (RecentWords).

    Every change of `context` is announced by `on_change(added)`: the text
    added at its end, or None when it was replaced or shortened."""

    def __init__(self, lexicon, personal, on_change):
        self.lexicon = lexicon
        self.personal = personal
        self._on_change = on_change
        self.context = ""
        self.prev = None
        self.after = ""
        self.recent = RecentWords()
        # One HistoryEntry per piece of context since the last re-prime,
        # newest last, for undo; older ones may already have scrolled out of
        # a context cut to the window. Bounded, as the daemon runs for days.
        self.history = collections.deque(maxlen=50)
        # Terms counted when typed, with the commit number they were typed
        # at, whose occurrence the text before the cursor has not shown yet:
        # that sighting must not count again. Forgotten after TYPED_MEMORY
        # commits.
        self._typed_unseen = collections.defaultdict(collections.deque)
        self._commits = 0

    # ------------------------------------------------------------ commits

    def commit(self, word, pieces, symbols=None):
        """`word`, chosen from the candidates, joins the context, and it and
        its `pieces` (the lexicon words it is made of) are learned. With
        `symbols`, the Zhuyin it was typed as, the choice is recorded too, so
        it ranks first for them next time."""
        if word.isascii() and not ENGLISH_WORD.fullmatch(word):
            old_prev = self.prev
            # Privacy & precision: never save multi-word/path/CLI strings in
            # personal.uni or personal.picks (which sync in model.json), and
            # only count mixed-case/alphanumeric proper terms (looks_like_term)
            # from space-separated phrases (never fragments of utf-8 / paths).
            words = (
                [m.group() for m in ENGLISH_WORD.finditer(word) if looks_like_term(m.group())]
                if " " in word and not any(ch in word for ch in "/.")
                else []
            )
            english = tuple(w for w in words if self._learn_typed(w))
            self.prev = None
            self.history.append(HistoryEntry(word, old_prev, [], english, None, time.monotonic()))
            self._commits += 1
            self._append(word)
            return
        learned = []
        english = (word,) if ENGLISH_WORD.fullmatch(word) and self._learn_typed(word) else ()
        for piece in pieces:
            learned.append((piece, self.prev))
            self.prev = piece
        if len(pieces) > 1:
            # The phrase itself too, so the next time it is typed it ranks
            # by how often it was chosen, not only its pieces.
            learned.append((word, None))
            self.lexicon.add_phrase(word, pieces)
        for taught, prev in learned:
            self.personal.learn(taught, prev)
            self.recent.add(taught)
        pick = None
        if symbols and len(symbols) >= tuning.PICK_MIN_SYMBOLS:
            pick = (symbols, word)
            self.personal.learn_pick(symbols, word)
        self.history.append(HistoryEntry(word, learned[0][1], learned, english, pick, time.monotonic()))
        self.lexicon.counts_changed(pieces + (word,))
        self._commits += 1
        self._append(word)

    def commit_english(self, text):
        """English typed outside the candidates (Shift+letter): a word,
        counted as a term, or with the front end's "English until Enter" a
        phrase, of which only the words that look like names count (see
        looks_like_term): the rest is ordinary English, not the user's terms."""
        words = [m.group() for m in ENGLISH_WORD.finditer(text)]
        if len(words) > 1:
            words = [w for w in words if looks_like_term(w)]
        english = tuple(w for w in words if self._learn_typed(w))
        self.history.append(HistoryEntry(text, self.prev, [], english, None, time.monotonic()))
        self.prev = None
        self._commits += 1
        self._append(text)

    def commit_text(self, text):
        """Raw text (punctuation): context only, not learned."""
        self.history.append(HistoryEntry(text, self.prev, [], ()))
        self.prev = None
        self._commits += 1
        self._append(text)

    def _append(self, text):
        self.context += text
        if len(self.context) > tuning.MAX_CONTEXT_CHARS:
            self.context = self.context[-tuning.CLIENT_CONTEXT_CHARS:]
            self._on_change(None)
        else:
            self._on_change(text)

    def undo(self):
        """Take back the last commit, and what it taught; returns its text."""
        if not self.history:
            return None
        text = self._pop_entry().text
        self._on_change(None)
        return text

    def _pop_entry(self):
        """Drop the last history entry from the context and unlearn what it
        taught (the caller announces the change)."""
        entry = self.history.pop()
        for word, prev in reversed(entry.learned):
            self.personal.learn(word, prev, sign=-1)
            self.recent.take_back(word)
            if self.lexicon.is_phrase(word) and self.personal.uni[word] <= 0:
                self.lexicon.remove_phrase(word)
        if entry.pick:
            self.personal.learn_pick(*entry.pick, sign=-1)
        for term in entry.english:
            self.personal.learn_english(term, sign=-1)
            typed = self._typed_unseen.get(term)
            if typed:
                typed.pop()
                if not typed:
                    del self._typed_unseen[term]
        self.lexicon.counts_changed([word for word, _ in entry.learned])
        self.prev = entry.prev
        self.context = self.context[:max(0, len(self.context) - len(entry.text))]
        return entry

    # ------------------------------------------------------------ English terms

    def _learn_typed(self, word):
        """Count an English term the user typed. Returns whether it counted
        (stopwords and non-words do not)."""
        if not self.personal.learn_english(word):
            return False
        self._typed_unseen[word].append(self._commits)
        return True

    def _take_typed(self, word):
        """True if `word` was typed recently and not yet seen in context; consumes it."""
        typed = self._typed_unseen.get(word)
        while typed and typed[0] < self._commits - tuning.TYPED_MEMORY:
            typed.popleft()  # the app never showed it: forget
        taken = bool(typed)
        if taken:
            typed.popleft()
        if not typed:
            self._typed_unseen.pop(word, None)
        return taken

    def observe_context(self, text, cut=None):
        """Learn English terms from the text before the cursor, each occurrence once.

        An occurrence is identified by the term and the OCCURRENCE_PREFIX
        characters before it, which stay the same as the user keeps typing
        after it. In a full window, terms too close to its start are skipped
        (their prefix shifts as the window slides), as is a term ending at the
        cursor (it may be half typed). The first sighting of a term just typed
        is that same occurrence, already counted. `cut`: whether the front
        end cut the text at its window; None (unknown) judges by length, which
        an emoji (two UTF-16 units there, one character here) can fool.
        """
        text = strip_invisible(text)
        full = cut if cut is not None else len(text) >= tuning.CLIENT_CONTEXT_CHARS
        for m in english_terms(text):
            if (full and m.start() < tuning.OCCURRENCE_PREFIX) or m.end() == len(text):
                continue
            word = m.group()
            before = text[max(0, m.start() - tuning.OCCURRENCE_PREFIX):m.start()]
            if self.personal.first_sighting(occurrence_key(before + word)) and not self._take_typed(word):
                self.personal.learn_english(word)

    # ------------------------------------------------------------ the text in the app

    def set_after(self, after):
        """The text after the cursor in the app (None if it does not say):
        its Chinese characters up to the first other one (punctuation, a
        space, Latin text), at most RIGHT_CONTEXT_CHARS of them, are what
        the candidates should run into (RIGHT_NGRAM_WEIGHT, RIGHT_LM_TOP).
        Scores of it are remembered by the text, so nothing needs
        forgetting when it changes."""
        right = ""
        for ch in strip_invisible(after)[:max(0, tuning.RIGHT_CONTEXT_CHARS)]:
            if not cs.is_cjk(ch):
                break
            right += ch
        self.after = right

    def set_context(self, text, after=None, deleted=None):
        """Align the context with the text before the cursor in the app.

        No-op when it already ends that way (our own commits). When it lacks
        our last commits: if a deleting key reached the app (`deleted`, how
        many since our last commit, counted by the front end; None if
        unknown), they were deleted there and may be taken back (see
        _take_back); if not, the app has not shown them yet, and our context
        stays. When it is our context plus more (a space or English typed
        past the input method), only the addition is new; otherwise the text
        replaces it. The previous word is kept only if the text still ends
        with it. `after`: the first few characters after the cursor, if the
        app says; when it starts with our missing entries, the cursor was
        moved back over them, and the text replaces the context; the
        candidates are ranked to run into it too (set_after). Returns the
        words taken back.
        """
        self.set_after(after)
        after = strip_invisible(after)
        text = strip_invisible(text)[-tuning.CLIENT_CONTEXT_CHARS:]
        if self._shows(text):
            return []
        taken_back = []
        missing = self._missing_entries(text)
        if missing:
            gone = "".join(entry.text for entry in missing)
            moved_back = after and gone[:len(after)] == after[:len(gone)]
            if not moved_back:
                if not (deleted and deleted > 0):
                    return []  # the app has not shown our last commits yet: keep our context
                taken_back = self._take_back(missing)
                if self._shows(text):
                    return taken_back
        shared = overlap(self.context, text)
        if text and shared >= min(len(text), tuning.CONTEXT_OVERLAP_MIN):
            self.prev = None  # something now sits between the last word and the next
            self.history.append(HistoryEntry(text[shared:], None, [], ()))
            self._append(text[shared:])
            return taken_back
        self.context = text
        self.history.clear()  # it no longer lines up with the context
        if self.prev and not text.endswith(self.prev):
            self.prev = None
        self._on_change(None)
        return taken_back

    def _shows(self, text):
        """Whether the app's text is the end of our context."""
        return self.context.endswith(text) and bool(text or not self.context)

    def _missing_entries(self, text):
        """If the app's text `text` is our context without its last few
        history entries (at most CORRECTION_MAX_WORDS of them commits):
        those, oldest first; else none. Deleted there, or not shown yet."""
        missing, length, commits = [], 0, 0
        for entry in reversed(self.history):
            missing.insert(0, entry)
            length += len(entry.text)
            commits += entry.committed_at is not None
            if commits > tuning.CORRECTION_MAX_WORDS or length > len(self.context):
                break
            if deleted_to(self.context[:len(self.context) - length], text):
                return missing
        return []

    def _take_back(self, entries):
        """The last history entries, `entries`, were deleted in the app (the
        caller saw a deleting key, and they are not right after the cursor).
        Their commits are unlearned when it looks like a correction: the
        newest at most CORRECTION_SECONDS old now that new input starts.
        Returns the words taken back, oldest first."""
        commits = [entry for entry in entries if entry.committed_at is not None]
        if not commits or time.monotonic() - commits[-1].committed_at > tuning.CORRECTION_SECONDS:
            return []
        for _ in entries:
            self._pop_entry()
        self._on_change(None)
        return [entry.text for entry in commits]


def strip_invisible(text):
    """`text` ("" for None) without the BOM and zero-width characters that
    Electron and Chromium editors insert."""
    return _INVISIBLE.sub("", text) if text else ""


def overlap(old, new):
    """Length of the longest end of `old` that `new` starts with."""
    for n in range(min(len(old), len(new)), 0, -1):
        if old.endswith(new[:n]):
            return n
    return 0


def deleted_to(rest, text):
    """Whether the app's text before the cursor, `text`, is our context with
    its end deleted, leaving `rest`. An empty field is more likely a new one
    (a message sent) than all text deleted, and a short text must match
    exactly; `text` may run further back than `rest` when our context was
    cut to the app's window."""
    if not text:
        return False
    if len(text) < tuning.CONTEXT_OVERLAP_MIN:
        return rest == text
    return rest.endswith(text) or (len(rest) >= tuning.CONTEXT_OVERLAP_MIN and text.endswith(rest))
