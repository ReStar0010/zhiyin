"""Orders the candidates of one input. Within a cost, by

    P = a·P_lm(w | text so far)
        + P(keys | w)·(b·P_personal(w) + c·P_personal(w | previous word)
                       + d·P_recent(w) + e·P_screen(w))

(a, b, c: tuning.MIXTURE_WEIGHTS; d: RECENT_WEIGHT; e: SCREEN_WEIGHT).
P(keys | w) is relative to the word that explains the keys best; P_lm has it
too, among its adjustments. Only the top_k words by personal and corpus
frequency, every word the user has typed before and every candidate that is
no lexicon word are scored by the LM; the rest follow by corpus frequency.
P_lm of a Chinese word is first adjusted by the n-gram and the typing model
(ngram.py). When the user types in the middle of a sentence, the n-gram also
scores how each word runs into the Chinese text after the cursor, and the LM
ranks the first few again by it (RIGHT_NGRAM_WEIGHT, RIGHT_LM_TOP).

The LM is what costs time, so words of several tokens start with an upper
bound of their score, which is free (lm_scores.py), and only those that could
reach page one get exact ones.
"""

import math
import time

from . import fuzzy, tuning


def rank(engine, symbols):
    """Ranked candidates and timings in ms: {'total', 'lm', 'scored'}."""
    start = time.perf_counter()
    costs = engine.candidates(symbols)
    if not costs:
        return [], {"total": 0.0, "lm": 0.0, "scored": 0}
    scores = engine.scores
    if scores:
        scores.seconds = 0.0
    ranking = Ranking(engine, symbols, costs)
    ranked = ranking.order()
    if scores and engine.fuzzy and len(symbols) >= 3:
        ranked = fuzzy.rescue(engine, symbols, ranked)
    return ranked, {
        "total": 1000 * (time.perf_counter() - start),
        "lm": 1000 * scores.seconds if scores else 0.0,
        "scored": len(ranking.scored),
    }


class Ranking:
    def __init__(self, engine, symbols, costs):
        self.engine = engine  # read only, but for the scores it remembers
        self.symbols = symbols
        self.costs = costs
        self.occ = engine.lexicon.occ
        self.personal = engine.personal
        self.scores = engine.scores
        self.fusion = engine.fusion
        self.prev = engine.prev
        self.recent = engine.session.recent
        self.on_screen = engine.on_screen
        copied = engine.copied.active()
        self.scored = self._words_to_score(copied)
        self._scored_set = set(self.scored)
        if self.scores is None:
            return  # frequency alone orders them (key), which needs nothing below
        self.scores.look_up(self.scored)
        self._total = self.personal.total
        self._prev_count = self.personal.uni[self.prev] if self.prev else 0
        typed = "".join(symbols)
        self._picked = self.personal.picks.get(typed, {}) if len(symbols) >= tuning.PICK_MIN_SYMBOLS else {}
        # Nats added to each word's LM score, and its variant spellings
        # (NgramFusion.adjustments and variant_groups).
        self._adjust, self._variants, self._right = {}, {}, ""
        self._commit_bonus = {}
        # How well each word explains the keys, 1 for the best: what the
        # user writes often should not win for keys it is rarely typed as.
        self._fit = {}
        self._keys_logps = {}
        if self.fusion is not None:
            self._right = self.fusion.right_text(engine.after)
            keys_logps = self.fusion.keys_logps(self.scored, costs, symbols)
            self._keys_logps = keys_logps
            best = max(keys_logps.values(), default=0.0)
            self._fit = {w: math.exp(logp - best) for w, logp in keys_logps.items()}
            self._adjust = self.fusion.adjustments(self.scored, keys_logps, self._right, self.scores)
            self._variants = self.fusion.variant_groups(self.scored, self._right)
        for word in copied:
            if word in self._scored_set:
                self._adjust[word] = self._adjust.get(word, 0.0) + tuning.BOOST_BONUS

    def _words_to_score(self, copied):
        uni, readings, top_k = self.personal.uni, self.engine.lexicon.readings, self.engine.top_k
        words = sorted(
            (w for w in self.costs if w in readings),
            key=lambda w: (self.costs[w], -uni[w], -self.occ.get(w, 0), w),
        )
        return (
            words[:top_k]
            + [w for w in words[top_k:] if uni[w] > 0 or w in copied]
            + [w for w in self.costs if w not in readings]
        )

    # ------------------------------------------------------------ a word's key

    def key(self, word, bounds=True):
        """What `word` sorts by, highest first: typed-in-order matches first;
        within them the scored words by the mixture, then the rest by
        frequency. With `bounds`, a word without an exact score yet counts
        with its upper bound; without, among the rest, so that no loose bound
        outranks an exact score."""
        frequency = math.log(self.occ.get(word, 0) or 0.5)
        logp = self._word_logp(word, bounds) if self.scores and word in self._scored_set else None
        uni = self.personal.uni[word]
        if logp is None:
            return (-self.costs[word], 0, uni, frequency)
        lm_weight, uni_weight, bi_weight = self.engine.weights
        if tuning.V03_RANKING and getattr(self.engine, "v03", None) and self.engine.v03.ready:
            # In v0.3, apply bounded log-scale piece-level personal/recent/screen
            # bonuses directly in nats (zero linear-probability scale mismatch,
            # strictly monotone-increasing for exact deletion monotonicity).
            personal_nats = self.engine.v03.personal_log_bonus(self, word)
            bonus = tuning.PICK_BONUS * math.log1p(self._picked[word]) if word in self._picked else 0.0
            return (-self.costs[word], 1, logp + personal_nats + bonus, frequency)
        # How much the user, and the text on the screen, uses the word.
        use = uni_weight * uni / self._total if self._total else 0.0
        if self._prev_count:
            use += bi_weight * self.personal.bi[(self.prev, word)] / self._prev_count
        use += tuning.RECENT_WEIGHT * self.recent.share(word) + tuning.SCREEN_WEIGHT * self.on_screen.share(word)
        p = lm_weight * math.exp(logp) + self._fit.get(word, 1.0) * use
        bonus = tuning.PICK_BONUS * math.log1p(self._picked[word]) if word in self._picked else 0.0
        return (-self.costs[word], 1, math.log(max(p, 1e-300)) + bonus, frequency)

    def _own_logp(self, word, bounds):
        """The LM's log-probability of `word`, or its bound if `bounds` (else
        None) until scored, adjusted."""
        logp = self.scores.exact.get(word)
        if logp is None:
            if not bounds:
                return None
            logp = self.scores.bounds[word]
        return logp + self._adjust.get(word, 0.0) + self._commit_bonus.get(word, 0.0)

    def _word_logp(self, word, bounds):
        """_own_logp; for a variant spelling, its group's best instead, less
        how far the n-gram puts it below the group's best spelling. Siblings
        count with bounds only as the word does, so a key with bounds still
        bounds the key once all are scored."""
        own = self._own_logp(word, bounds)
        if own is None or word not in self._variants:
            return own
        group, best_spelling = self._variants[word]
        best = max(s for s in (self._own_logp(v, bounds) for v in group) if s is not None)
        return best + tuning.VARIANT_NGRAM_WEIGHT * (self.fusion.spelling_logp(word, self._right) - best_spelling)

    def _unscored_spellings(self, words):
        """The words still bounded that the keys of `words` come from: the
        words themselves and their variant spellings, each once."""
        return list(dict.fromkeys(
            v for w in words for v in (self._variants[w][0] if w in self._variants else (w,))
            if v in self.scores.bounds
        ))

    def _is_final(self, word):
        """Whether scoring can no longer lower the word's key."""
        return not self._unscored_spellings([word])

    # ------------------------------------------------------------ the order

    def _sorted(self, bounds=True):
        return sorted(self.costs, key=lambda w: self.key(w, bounds), reverse=True)

    def order(self):
        """All candidates, best first; page one (Engine.exact_top) as if every
        word had an exact score."""
        ranked = self._sorted()
        if self.scores is None:
            return ranked
        exact_top = self.engine.exact_top
        page = len(ranked) if exact_top is None else min(exact_top, len(ranked))
        by_bounds = True  # whether words below page one are sorted by bounds
        if not all(map(self._is_final, ranked[:page])):
            by_bounds = self._score_page(ranked, page)
            ranked = self._sorted(by_bounds)
        right = self.engine.after[:max(0, tuning.RIGHT_LM_CHARS)]
        if right and tuning.RIGHT_LM_TOP > 0:
            ranked = self._run_into(right, ranked, by_bounds)
        elif (
            not right
            and tuning.COMMIT_TOP > 0
            and tuning.COMMIT_WEIGHT > 0
            and getattr(self.scores.lm, "commit_token_id", None) is not None
        ):
            ranked = self._commit_boundary(ranked, by_bounds)
        if not right and tuning.V03_RANKING and getattr(self.engine, "v03", None) and self.engine.v03.ready:
            ranked = self.engine.v03.rerank(
                self, ranked, self.symbols,
                copy_scores=getattr(self.engine, "_last_copy_scores", None),
            )
        return ranked

    def _score_page(self, ranked, page):
        """Score what page one needs. Returns whether the bounds of the other
        words may still order them."""
        scores, budget = self.scores, self.engine.prefix_budget
        in_full = self.engine.exact_top is None
        max_cost = math.inf if in_full else self.costs[ranked[page - 1]]
        contenders = self._contenders(page, max_cost)
        if in_full or budget is None:
            scores.score(contenders)
            return True
        if scores.fit(contenders, budget):
            scores.score(contenders)
            scores.tighten(self.scored)
            return True
        # Too much for one pass: first the words the budget is best spent on,
        # then the contenders those left, fewer now that page one's exact
        # keys are higher. Without this second pass they fell to the
        # frequency tier (進度 for ㄐㄉ went from 3rd to 33rd).
        scores.score(self._best_within(budget, max_cost, contenders))
        scores.tighten(self.scored)
        scores.score(self._contenders(page, max_cost))
        return False

    def _contenders(self, page, max_cost):
        """The bounded words to score so that page one's keys are final: the
        bounded spellings of each word (within max_cost) whose key is not
        final yet and reaches the page-th of the keys words are sure to
        reach. No other word can change page one, since scoring only lowers a
        key."""
        # The keys words are sure to reach: without bounds, of the words not
        # bounded themselves. That is the final key, or for a word whose
        # variant spelling is still bounded, what its scored spellings give
        # it, which scoring can only raise. With bounds, that sibling's could
        # lift the word, and so the floor, above where scoring leaves it, and
        # words that belong on the page would go unscored.
        reached = sorted(
            (self.key(w, bounds=False) for w in self.costs if w not in self.scores.bounds), reverse=True
        )
        floor = reached[page - 1] if len(reached) >= page else None
        return self._unscored_spellings(
            w for w in self._sorted()
            if self.costs[w] <= max_cost and not self._is_final(w) and (floor is None or self.key(w) >= floor)
        )

    def _best_within(self, budget, max_cost, contenders):
        """The words to score with at most `budget` token prefixes: by the
        first token's score, the n-gram and frequency, best first, as long as
        their prefixes fit; then the contenders those prefixes complete.

        Prefixes already evaluated count against the budget too: when
        precomputing covered the best words, there is nothing left to
        evaluate here, and the second pass has less to do."""
        uni, bi, scores = self.personal.uni, self.personal.bi, self.scores

        def priority(word):
            after_prev = bi[(self.prev, word)] if self._prev_count else 0
            count = (self.occ.get(word, 0) or 0.5) + 100 * uni[word] + 500 * after_prev
            logp = scores.first_logp(word) + self._adjust.get(word, 0.0)
            return self.costs[word], -(logp + tuning.PRIORITY_COUNT_WEIGHT * math.log(count))

        pool = [w for w in self.scored if self.costs[w] <= max_cost and scores.prefixes(w)]
        spent = set()
        chosen = {}  # in order
        for word in sorted(pool, key=priority):
            prefixes = scores.prefixes(word)
            if not spent or len(spent | prefixes) <= budget:
                spent |= prefixes
                if word in scores.bounds:
                    chosen[word] = True
        for word in contenders:
            if all(p in spent or scores.evaluated(p) for p in scores.prefixes(word)):
                chosen[word] = True
        return list(chosen)

    def _run_into(self, right, ranked, by_bounds):
        """The first RIGHT_LM_TOP ranked again, by their keys with the LM's
        log P(`right`, the text after the cursor | context + word) added to
        the mixture's score. Those the LM did not score keep their keys, and
        equal keys their order."""
        head, rest = ranked[:tuning.RIGHT_LM_TOP], ranked[tuning.RIGHT_LM_TOP:]
        # Below page one, an order by bounds may hold a word by its
        # first-token bound, which the right text's term would carry up past
        # exact scores: score those first, so every key here is exact.
        if by_bounds:
            self.scores.score(self._unscored_spellings(head))
        keys = {w: self.key(w, bounds=False) for w in head}
        scored = [w for w in head if keys[w][1] == 1]
        for word, logp in zip(scored, self.scores.right_logps(scored, right)):
            cost, tier, score, frequency = keys[word]
            keys[word] = (cost, tier, score + tuning.RIGHT_LM_WEIGHT * logp, frequency)
        return sorted(head, key=keys.__getitem__, reverse=True) + rest

    def _commit_boundary(self, ranked, by_bounds):
        """The first COMMIT_TOP ranked again, with COMMIT_WEIGHT *
        log P(<|commit|> | context + word) folded into each scored candidate's
        LM log-probability (leaving personal/recent/screen shares untouched)."""
        head, rest = ranked[:tuning.COMMIT_TOP], ranked[tuning.COMMIT_TOP:]
        if by_bounds:
            self.scores.score(self._unscored_spellings(head))
        spellings = list(dict.fromkeys(
            v for w in head if w in self._scored_set
            for v in (self._variants[w][0] if w in self._variants else (w,))
            if v in self.scores.exact
        ))
        if not spellings:
            return ranked
        cw = tuning.COMMIT_WEIGHT
        for v, lp in zip(spellings, self.scores.commit_logps(spellings)):
            self._commit_bonus[v] = cw * lp
        try:
            keys = {w: self.key(w, bounds=False) for w in head}
            return sorted(head, key=keys.__getitem__, reverse=True) + rest
        finally:
            self._commit_bonus.clear()
