"""Character n-gram of Taiwanese writing (PTT), and the lattices of
characters that typed Zhuyin reads as.

engine/ngram.py uses them (constants and what they were measured to do:
engine/tuning.py, from NGRAM_WEIGHT on): each Chinese candidate's LM score
gains a share of its n-gram log-probability, and for Zhuyin typed without
tones the lattices' best texts join the candidates: SyllableLattice's, every
character typed as its whole syllable, and PrefixLattice's, each character
typed as its whole syllable or its first symbol alone. The LM, trained mostly
on Simplified text, misses Taiwanese spellings and phrasings that the PTT
counts know, and abbreviated input is rarely a lexicon word or a join of the
few that the engine tries.

The table (TABLE_NAME, written by tools/modern_corpus.py chartable) is a pickled
dict from text to count: every string of 1 to ORDER characters seen at least
modern_corpus.CHAR_MIN_COUNT times in the PTT training clauses, and every
single character; save_packed writes it as arrays beside it, which load
faster and in far less memory. CPU only.
"""

import array
import bisect
import collections
import heapq
import math
import os
import pickle

import collision_stats as cs

ORDER = 3  # characters per n-gram: the table holds strings up to this long
# The table's file in data/corpora/ptt, named by ORDER: a table built for
# another order is never read as this one (the engine runs without the
# n-gram until tools/modern_corpus.py chartable builds it).
TABLE_NAME = f"char{ORDER}.pkl"
BACKOFF = 0.4  # stupid backoff's factor for each character of history dropped
UNSEEN_COUNT = 0.5  # count given a character the table has never seen
LATTICE_MEMO_LIMIT = 5000  # typed prefixes whose beams SyllableLattice remembers
# PrefixLattice's: its beams are wider (tuning.PREFIX_BEAM texts), and at
# 5000 they could hold 50-80 MB when the left context stays (set_left
# forgets them).
PREFIX_MEMO_LIMIT = 500
# Entries (characters with counts) that CountRows keeps unpacked, about 10 MB.
ROW_MEMO_ENTRIES = 100_000

_TONES = str.maketrans("", "", cs.TONE_MARKS + cs.TONE1)


def toneless(zhuyin):
    """Zhuyin without its tone marks (ㄧㄡˇ -> ㄧㄡ)."""
    return zhuyin.translate(_TONES)


_CHAR_BITS = 21  # any Unicode character: a history of three fits a 64-bit key


def packed_path(path):
    """Where the packed copy of the table at `path` goes: char3.npz beside
    char3.pkl."""
    return os.path.splitext(path)[0] + ".npz"


def table_file(path):
    """The file CharNgram.load(path) reads: the packed copy, unless the
    table it was made from is newer; else the table; None with neither."""
    packed = packed_path(path)
    if not os.path.exists(path):
        return packed if os.path.exists(packed) else None
    if os.path.exists(packed) and os.path.getmtime(packed) >= os.path.getmtime(path):
        return packed
    return path


def pack(counts):
    """The table (a dict from text to count) as arrays, for CharNgram:
    `chars` and `char_counts`, the single characters; and the longer strings
    by history (their characters but the last): `histories`, sorted keys, of
    which the i-th is followed by the characters `nexts` with the counts
    `next_counts`, from `starts[i]` to `starts[i + 1]`."""
    import numpy as np

    chars = [text for text in counts if len(text) == 1]
    keys, nexts, values = [np.empty(0, np.int64)], [np.empty(0, np.uint32)], [np.empty(0, np.uint32)]
    for length in sorted({len(text) for text in counts if len(text) > 1}):
        texts = [text for text in counts if len(text) == length]
        codes = np.frombuffer("".join(texts).encode("utf-32-le"), dtype=np.uint32).reshape(-1, length)
        key = np.zeros(len(texts), dtype=np.int64)
        for column in range(length - 1):
            key = (key << _CHAR_BITS) | codes[:, column]
        keys.append(key)
        nexts.append(codes[:, -1])
        values.append(np.array([counts[text] for text in texts], dtype=np.uint32))
    key = np.concatenate(keys)
    order = np.argsort(key, kind="stable")
    histories, starts = np.unique(key[order], return_index=True)
    return {
        "chars": np.array([ord(char) for char in chars], dtype=np.uint32),
        "char_counts": np.array([counts[char] for char in chars], dtype=np.uint32),
        "histories": histories,
        "starts": np.append(starts, len(key)).astype(np.uint32),
        "nexts": np.concatenate(nexts)[order],
        "next_counts": np.concatenate(values)[order],
    }


def save_packed(path):
    """Write the packed copy of the table at `path` (release/build_app.sh
    ships it instead of the table). Returns where."""
    import numpy as np

    with open(path, "rb") as f:
        arrays = pack(pickle.load(f))
    out = packed_path(path)
    with open(out + ".tmp", "wb") as f:
        np.savez(f, **arrays)
    os.replace(out + ".tmp", out)
    return out


class CountRows:
    """The counts of strings of 2+ characters, by history (see pack). As a
    dict of 1.2 million strings they took about 160 MB; as arrays, about 12.
    A history's row is unpacked into a dict when first asked for, and kept
    until ROW_MEMO_ENTRIES are."""

    def __init__(self, packed, chars):
        """packed: pack()'s arrays; chars: the table's single characters,
        whose string objects the unpacked rows share."""
        self._shared = {ord(char): char for char in chars}
        # Python arrays: their items are plain ints, and bisect is quick on them.
        self._histories = array.array("q", packed["histories"].tobytes())
        self._starts = array.array("I", packed["starts"].tobytes())
        self._nexts = array.array("I", packed["nexts"].tobytes())
        self._next_counts = array.array("I", packed["next_counts"].tobytes())
        self._memo = {}
        self._unpacked = 0  # entries in _memo, each row counted as one more

    def row(self, history):
        """{character: count} for the characters seen right after `history`
        (1 or more characters); empty if none was. Not to be changed."""
        row = self._memo.get(history)
        if row is None:
            key = 0
            for char in history:
                key = (key << _CHAR_BITS) | ord(char)
            i = bisect.bisect_left(self._histories, key)
            if i < len(self._histories) and self._histories[i] == key:
                start, end = self._starts[i], self._starts[i + 1]
                shared = self._shared
                row = {
                    shared.get(code) or chr(code): count
                    for code, count in zip(self._nexts[start:end], self._next_counts[start:end])
                }
            else:
                row = {}
            if self._unpacked > ROW_MEMO_ENTRIES:
                self._memo.clear()
                self._unpacked = 0
            self._memo[history] = row
            self._unpacked += len(row) + 1
        return row


class CharNgram:
    """Stupid-backoff scores (Brants et al., 2007) from a table of character
    string counts: a character's relative frequency after the longest
    history the table has seen it after, times BACKOFF for each history
    character dropped. Not normalized, but used as a log-probability."""

    def __init__(self, packed, order=ORDER, backoff=BACKOFF):
        """packed: the table as pack() gives it."""
        self.unigrams = dict(zip(map(chr, packed["chars"].tolist()), packed["char_counts"].tolist()))
        self.rows = CountRows(packed, self.unigrams)
        self.order = order
        self._log_backoff = math.log(backoff)
        total = sum(self.unigrams.values())
        self._unseen_logp = math.log(UNSEEN_COUNT / total)
        self._unigram_logp = {
            char: math.log((c + UNSEEN_COUNT) / total) for char, c in self.unigrams.items()
        }

    @classmethod
    def load(cls, path):
        """The table at `path`, from its packed copy if there is one
        (table_file): reading the table itself leaves some 150 MB more with
        the process, freed but not returned to the system."""
        import numpy as np

        source = table_file(path) or path
        if source != path:
            with np.load(source, allow_pickle=False) as arrays:
                return cls({name: arrays[name] for name in arrays.files})
        # Unpickling can run code: fine for a table built on this machine
        # from the corpus in data/corpora/ptt, never for a downloaded one.
        with open(path, "rb") as f:
            return cls(pack(pickle.load(f)))

    def count(self, text):
        """How often the table has `text` (None if it does not)."""
        return self.unigrams.get(text) if len(text) == 1 else self.rows.row(text[:-1]).get(text[-1])

    def scorer(self, history):
        """A function from a character to its log score right after the
        text `history`: for scoring many characters after one history, whose
        own counts it looks up once."""
        uni_get = self._unigram_logp.get
        unseen = self._unseen_logp
        log = math.log
        h = history[max(0, len(history) - (self.order - 1)):]
        levels = []  # (counts after the history's end, that end's count, the penalty for what was dropped)
        penalty = 0.0
        while h:
            levels.append((self.rows.row(h).get, self.count(h), penalty))
            h = h[1:]
            penalty += self._log_backoff

        def logp(char):
            for after_get, end_count, dropped in levels:
                count = after_get(char)
                if count:
                    return dropped + log(count / (end_count or count))
            return penalty + uni_get(char, unseen)

        return logp

    def char_logp(self, history, char):
        """Log score of `char` right after the text `history`."""
        return self.scorer(history)(char)

    def logp(self, text, left=""):
        """Log score of `text` right after the text `left`."""
        score = 0.0
        history = left
        for char in text:
            score += self.char_logp(history, char)
            history += char
        return score


class Lattice:
    """A beam search over the ways to cut toneless Zhuyin into pieces, one
    per character, for the texts it reads as, best first by the n-gram
    after the text before the input (`left`, see set_left) and by what a
    subclass adds (_extend).

    Each typed position keeps its `beam` best texts, each one of the best
    texts over an earlier position followed by a character the symbols in
    between stand for. A position's beam depends only on the symbols before
    it, so it is remembered by them (up to `memo_limit` positions) and a
    keystroke costs one position.
    """

    memo_limit = LATTICE_MEMO_LIMIT

    def __init__(self, ngram, beam):
        self.ngram = ngram
        self.beam = beam
        self.left = ""
        self._beams = {}  # typed prefix -> its position's [(score, text)], after `left`

    def set_left(self, left):
        """Read texts as following `left`; the remembered beams are stale."""
        self.left = left
        self._beams.clear()

    def nbest(self, typed, k):
        """The best k [(score, text)] for the toneless symbols `typed` (a
        string), best first; [] when no text reads them."""
        beams = [[(0.0, "")]]  # beams[i]: the best texts over typed[:i]
        for end in range(1, len(typed) + 1):
            beam = self._beams.get(typed[:end])
            if beam is None:
                beam = self._extend(typed, end, beams)
                if len(self._beams) > self.memo_limit:
                    self._beams.clear()
                self._beams[typed[:end]] = beam
            beams.append(beam)
        return beams[-1][:k]

    def _extend(self, typed, end, beams):
        """The best texts over typed[:end], given those over each earlier
        position (`beams`)."""
        raise NotImplementedError

    def _best_extended(self, work, keep):
        """The `keep` best [(score, text)] of texts extended by a character.
        `work`: (bound, score, text, characters) per text and what may follow
        it, the characters as [(character, the log-probability of its
        typing)], likeliest typing first; bound: the score plus the first of
        those.

        The same texts as scoring every extension, with less work. The bound
        holds for all of a text's extensions (no n-gram log score is above
        0); texts go from the highest bound down, and each one's characters
        from the likeliest typing down, both stopping below `floor`: the
        keep-th best of the extended texts' first scores so far. A text's
        score can only rise after its first, so `floor` never passes the
        keep-th best score at the end, and nothing skipped could have been
        kept."""
        work.sort(key=lambda item: -item[0])
        best = {}  # text -> score
        best_get = best.get
        firsts = []  # min-heap: the first scores of up to `keep` texts, the best so far
        heappush = heapq.heappush
        heapreplace = heapq.heapreplace
        floor = -math.inf
        ngram = self.ngram
        row = ngram.rows.row
        count_get = ngram.unigrams.get
        uni_get = ngram._unigram_logp.get
        unseen = ngram._unseen_logp
        log_backoff = ngram._log_backoff
        log = math.log
        hist_len = ngram.order - 1
        left = self.left
        # The four loops below are one: the last scores through
        # CharNgram.scorer; the others have it written out for a trigram and
        # two, one or no characters of history, to save a call per character.
        if hist_len == 2:
            for bound, score, text, chars in work:
                if bound < floor:
                    break
                full = left + text
                h = full[-2:] if len(full) >= 2 else full
                n_h = len(h)
                if n_h == 2:
                    h1 = h[1]
                    after2 = row(h).get
                    after1 = row(h1).get
                    c2 = row(h[0]).get(h1)
                    c1 = count_get(h1)
                    pen2 = 2.0 * log_backoff
                    for char, cost in chars:
                        base = score + cost
                        if base < floor:
                            break
                        cnt = after2(char)
                        if cnt:
                            extended = base + log(cnt / (c2 or cnt))
                        else:
                            cnt = after1(char)
                            if cnt:
                                extended = base + log_backoff + log(cnt / (c1 or cnt))
                            else:
                                extended = base + pen2 + uni_get(char, unseen)
                        if extended < floor:
                            continue
                        cand = text + char
                        old = best_get(cand)
                        if old is None:
                            best[cand] = extended
                            if len(firsts) < keep:
                                heappush(firsts, extended)
                                if len(firsts) == keep:
                                    floor = firsts[0]
                            elif extended > firsts[0]:
                                heapreplace(firsts, extended)
                                floor = firsts[0]
                        elif extended > old:
                            best[cand] = extended
                elif n_h == 1:
                    after1 = row(h).get
                    c1 = count_get(h)
                    for char, cost in chars:
                        base = score + cost
                        if base < floor:
                            break
                        cnt = after1(char)
                        if cnt:
                            extended = base + log(cnt / (c1 or cnt))
                        else:
                            extended = base + log_backoff + uni_get(char, unseen)
                        if extended < floor:
                            continue
                        cand = text + char
                        old = best_get(cand)
                        if old is None:
                            best[cand] = extended
                            if len(firsts) < keep:
                                heappush(firsts, extended)
                                if len(firsts) == keep:
                                    floor = firsts[0]
                            elif extended > firsts[0]:
                                heapreplace(firsts, extended)
                                floor = firsts[0]
                        elif extended > old:
                            best[cand] = extended
                else:
                    for char, cost in chars:
                        base = score + cost
                        if base < floor:
                            break
                        extended = base + uni_get(char, unseen)
                        if extended < floor:
                            continue
                        cand = text + char
                        old = best_get(cand)
                        if old is None:
                            best[cand] = extended
                            if len(firsts) < keep:
                                heappush(firsts, extended)
                                if len(firsts) == keep:
                                    floor = firsts[0]
                            elif extended > firsts[0]:
                                heapreplace(firsts, extended)
                                floor = firsts[0]
                        elif extended > old:
                            best[cand] = extended
        else:
            for bound, score, text, chars in work:
                if bound < floor:
                    break
                logp = ngram.scorer(left + text)
                for char, cost in chars:
                    extended = score + cost
                    if extended < floor:
                        break
                    extended += logp(char)
                    if extended < floor:
                        continue
                    cand = text + char
                    old = best_get(cand)
                    if old is None:
                        best[cand] = extended
                        if len(firsts) < keep:
                            heappush(firsts, extended)
                            if len(firsts) == keep:
                                floor = firsts[0]
                        elif extended > firsts[0]:
                            heapreplace(firsts, extended)
                            floor = firsts[0]
                    elif extended > old:
                        best[cand] = extended
        return heapq.nlargest(keep, ((score, text) for text, score in best.items()))


class SyllableLattice(Lattice):
    """Texts that toneless Zhuyin reads as when every character is typed as
    its whole syllable (ㄧㄡㄨ: 有無, 優物, ...), by the n-gram alone: each
    syllable stands for the `per_syllable` characters read so that are
    commonest in the n-gram's table. Or, in nbest_but_last, when the last
    character is typed by its first symbol alone (ㄧㄡㄨ: 有完, ...), which
    stands for the `per_first` commonest characters."""

    def __init__(self, ngram, chars, per_syllable, per_first, beam):
        """chars: the (character, syllable) pairs it may use."""
        super().__init__(ngram, beam)
        counts = collections.defaultdict(dict)  # toneless syllable -> {char: its count}
        first_counts = collections.defaultdict(dict)  # the first symbol of a longer one -> the same
        for char, syllable in chars:
            syllable = toneless(syllable)
            counts[syllable][char] = ngram.unigrams.get(char, 0)
            if len(syllable) > 1:
                first_counts[syllable[0]][char] = ngram.unigrams.get(char, 0)
        self.chars = {
            syllable: sorted(found, key=lambda char: -found[char])[:per_syllable]
            for syllable, found in counts.items()
        }
        self.max_syllable = max(map(len, self.chars))
        # first symbol -> [(char, 0.0)], as _best_extended takes them
        self.chars_by_first = {
            symbol: [(char, 0.0) for char in sorted(found, key=lambda char: -found[char])[:per_first]]
            for symbol, found in first_counts.items()
        }

    def nbest_but_last(self, typed, k):
        """The best k [(score, text)] for `typed` with its last symbol the
        first of a longer syllable, and every character before typed whole."""
        chars = self.chars_by_first.get(typed[-1:])
        if not chars or len(typed) < 2:
            return []
        return self._best_extended(
            [(score, score, text, chars) for score, text in self.nbest(typed[:-1], self.beam)], k
        )

    def _extend(self, typed, end, beams):
        """The best texts over typed[:end]: those over each earlier position
        followed by a character read as the syllable from there to `end`."""
        best = {}  # text -> score
        for length in range(1, min(end, self.max_syllable) + 1):
            chars = self.chars.get(typed[end - length:end])
            if not chars:
                continue
            for score, text in beams[end - length]:
                logp = self.ngram.scorer(self.left + text)
                for char in chars:
                    extended = score + logp(char)
                    if extended > best.get(text + char, -math.inf):
                        best[text + char] = extended
        return heapq.nlargest(self.beam, ((score, text) for text, score in best.items()))


class PrefixLattice(Lattice):
    """Texts that toneless Zhuyin reads as when each character is typed as
    its whole syllable or its first symbol alone (ㄨㄅㄓㄉ: 我不知道, ...),
    by the n-gram plus the log-probability of each character's typing:
    `log_first` for its first symbol alone, `log_whole` for its whole
    syllable of two symbols or more, 0 for a syllable of one symbol (ㄦ, ㄗ,
    ㄚ), which leaves no choice (tuning.TYPED_IN_FULL's typing model).

    A piece of one symbol stands for the `per_first` characters whose
    syllable it starts and the `per_whole` whose syllable it is, commonest
    in the n-gram's table first; a longer piece, for the `per_whole` whose
    syllable it is. Not some of a syllable's symbols (ㄐㄧ for 見): typists
    rarely stop there, and each such piece would bring its own characters
    to crowd the beam.
    """

    memo_limit = PREFIX_MEMO_LIMIT

    def __init__(self, ngram, chars, per_whole, per_first, beam, log_first, log_whole):
        """chars: the (character, syllable) pairs it may use."""
        super().__init__(ngram, beam)
        whole = collections.defaultdict(dict)  # piece -> {char: its typing log-probability}
        first = collections.defaultdict(dict)  # the same, for the first symbol of a longer syllable
        for char, syllable in chars:
            syllable = toneless(syllable)
            if len(syllable) == 1:
                whole[syllable][char] = 0.0
            else:
                whole[syllable][char] = log_whole
                first[syllable[0]][char] = log_first
        counts = ngram.unigrams
        # piece -> [(char, its typing log-probability)], likeliest typing first
        self.chars = {}
        for piece in whole.keys() | first.keys():
            costs = {}
            for table, k in ((first, per_first), (whole, per_whole)):
                found = table.get(piece, {})
                for char in sorted(found, key=lambda char: -counts.get(char, 0))[:k]:
                    costs[char] = max(costs.get(char, -math.inf), found[char])
            self.chars[piece] = sorted(costs.items(), key=lambda item: -item[1])
        self.max_piece = max(map(len, self.chars))

    def _extend(self, typed, end, beams):
        """The best texts over typed[:end]: those over each earlier position
        followed by a character the piece from there to `end` stands for."""
        work = []
        for length in range(1, min(end, self.max_piece) + 1):
            chars = self.chars.get(typed[end - length:end])
            if chars:
                likeliest = chars[0][1]
                work += [(score + likeliest, score, text, chars) for score, text in beams[end - length]]
        return self._best_extended(work, self.beam)
