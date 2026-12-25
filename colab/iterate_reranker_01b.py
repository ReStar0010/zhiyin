#!/usr/bin/env python3
"""Post-training evaluation, failure-mode taxonomy, tuning sweep, MRR ledger,
and Experiment-Advisor diagnostic packet generator for Zhiyin-0.1B.

Subcommands:
  1. `sweep` (dev seed=1):
       Benchmarks Qwen3-0.6B-Base vs Zhiyin-0.1B (MLX 8-bit / 4-bit) across
       COMMIT_WEIGHT, NGRAM_WEIGHT, and latency-unlocked search widths
       (LM_BEAM_ABBREVIATED=16, top_k=120, RIGHT_LM_TOP=12) on dev seed 1
       without touching held-out seed 0.
  2. `diagnose` (dev seed=1):
       Compares two typing_eval worker JSON files (including Top-1, MRR, Top-4,
       Missing, latency, and fixed/broken) and buckets every miss/regression
       on quotable sets (ptt, gsd) by root cause.
  3. `ledger`:
       Summarizes 2+ experiment JSON outputs into a compact Markdown table
       (changes, Top-1, MRR, Top-4, Missing, p50/p95 ms, Fixed/Broken, sign-test p)
       ready for 3-to-5-experiment review cycles.
  4. `advisor-packet`:
       Builds a self-contained 3-part diagnostic Markdown packet for an
       Experiment Advisor (such as GPT-6.3 Astra):
         (A) Architecture, Loss/Temperature spec & empirical 0.1B score/margin
             distribution telemetry (Capacity-Gap diagnostics),
         (B) 30-50 stratified "Oracle/Helium right, 0.1B wrong" public bad cases
             (ptt & gsd only, never personal text) with per-candidate score
             component breakdowns (raw LM logp, <|commit|> logp, n-gram, keys,
             lexicon count, BPE token count),
         (C) Multi-experiment Top-1 / MRR / Top-4 / Loss review ledger.
  5. `blind` (held-out seed=0):
       Runs the full 300-case, 6-style, 3-set (ptt, gsd, personal) + --edit
       blind benchmark comparing Qwen3-0.6B-Base against the selected
       Zhiyin-0.1B configuration.
"""

import argparse
import collections
import json
import math
import os
import random
import statistics
import subprocess
import sys

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
for _sub in ("zhiyin", "tools", "evals"):
    _p = os.path.join(REPO_ROOT, _sub)
    if _p not in sys.path:
        sys.path.insert(0, _p)

EVAL_SCRIPT = os.path.join(REPO_ROOT, "evals", "typing_eval.py")
DEFAULT_OUT_DIR = os.path.join(REPO_ROOT, "build", "reranker_01b", "evals")

PARTICLE_CONFUSIONS = (
    set("的得地"),
    set("在再"),
    set("做作"),
    set("那哪"),
    set("他她它牠"),
    set("你妳"),
    set("帳賬"),
    set("板闆"),
    set("台臺"),
    set("里裡"),
    set("發髮"),
    set("後后"),
    set("周週"),
    set("游遊"),
)
TRAILING_PARTICLES = set("的了嗎吧呢啊喔哦啦嘛著得和與或而")


def _mrr(ranks):
    if not ranks:
        return 0.0
    return sum(0.0 if r is None else 1.0 / (r + 1) for r in ranks) / len(ranks)


def _p95(values):
    if not values:
        return 0.0
    if len(values) < 2:
        return float(values[0])
    return float(statistics.quantiles(values, n=20, method="inclusive")[-1])


def _quantiles_str(vals):
    if not vals:
        return "n=0"
    s = sorted(vals)
    n = len(s)

    def q(p):
        idx = min(n - 1, max(0, int(round(p * (n - 1)))))
        return s[idx]

    mean = sum(s) / n
    sd = statistics.stdev(s) if n >= 2 else 0.0
    return (
        f"n={n}, mean={mean:+.3f}, sd={sd:.3f} | "
        f"p10={q(0.10):+.3f}, p25={q(0.25):+.3f}, p50={q(0.50):+.3f}, p75={q(0.75):+.3f}, p90={q(0.90):+.3f}"
    )


def _sign_test_p(fixed, broken):
    n = fixed + broken
    if n == 0:
        return 1.0
    tail = sum(math.comb(n, i) for i in range(min(fixed, broken) + 1)) / (2 ** n)
    return min(1.0, 2.0 * tail)


def _run_worker(out_json, sets, styles, cases, seed, override_dict=None, edit=False):
    if os.path.exists(out_json):
        print(f"[reuse] {out_json}", flush=True)
        return out_json
    os.makedirs(os.path.dirname(os.path.abspath(out_json)), exist_ok=True)
    cmd = [
        sys.executable,
        EVAL_SCRIPT,
        "--worker",
        "new",
        "--out",
        out_json,
        "--sets",
        sets,
        "--styles",
        styles,
        "--cases",
        str(cases),
        "--seed",
        str(seed),
    ]
    if override_dict:
        cmd.extend(["--override", json.dumps(override_dict, ensure_ascii=False)])
    if edit:
        cmd.append("--edit")
    print("$", " ".join(cmd), flush=True)
    subprocess.run(cmd, check=True)
    return out_json


def _summarize_runs(baseline_path, other_paths):
    cmd = [
        sys.executable,
        EVAL_SCRIPT,
        "--compare",
        baseline_path,
        *other_paths,
        "--mixed-lm",
        "--examples",
        "3",
    ]
    subprocess.run(cmd, check=True)


def _classify_error(target, winner, rank, ctx_len=0, lex_occ_target=None, lex_occ_winner=None):
    if rank is None:
        return "1_missing_candidate_recall"
    if not winner:
        return "6_other_semantic_ambiguity"
    if len(winner) == len(target):
        diffs = [(a, b) for a, b in zip(target, winner) if a != b]
        if len(diffs) == 1:
            a, b = diffs[0]
            if any(a in grp and b in grp for grp in PARTICLE_CONFUSIONS):
                return "3_particle_or_variant_homophone"
            return "4_single_char_homophone"
    if winner[-1] in TRAILING_PARTICLES and target[-1] not in TRAILING_PARTICLES:
        return "2_prefix_or_trailing_particle_trap"
    if len(winner) >= 3 and winner[:-1] == target[:-1]:
        return "2_prefix_or_trailing_particle_trap"
    if lex_occ_target is not None and lex_occ_winner is not None:
        if lex_occ_target < 30 and lex_occ_winner > max(200, lex_occ_target * 10):
            return "5_long_tail_vs_high_freq_rival"
    if ctx_len >= 45:
        return "6_long_context_semantic_disambiguation"
    return "7_multiword_or_colloquial_phrase"


def _build_ledger_markdown(run_paths):
    loaded = [(os.path.splitext(os.path.basename(p))[0], json.load(open(p, encoding="utf-8"))) for p in run_paths]
    base_name, base_data = loaded[0]
    sets = [s for s in ("ptt", "gsd", "personal") if all(s in d for _, d in loaded)]
    if not sets:
        return "No common evaluation sets found across runs."

    styles = [
        st
        for st in ("tones", "full", "butlast", "first", "lastfull", "mixedT")
        if all(all(st in d[s]["styles"] for s in sets) for _, d in loaded)
    ]

    lines = [
        "### Experiment Review Ledger (Macro Average across Common Sets & Styles)",
        f"- Sets: `{', '.join(sets)}` | Styles: `{', '.join(styles)}` | Baseline: `{base_name}`\n",
        "| Experiment | LM | Overrides | Top-1 | MRR | Top-4 | Missing | p50 / p95 ms | +Fixed / -Broken | Sign-test p |",
        "|---|---|---|---:|---:|---:|---:|---:|---:|---:|",
    ]

    for name, data in loaded:
        run_meta = data.get("run", {})
        lm_str = os.path.basename(str(run_meta.get("lm", "?")))
        ov = run_meta.get("overrides") or {}
        ov_compact = {}
        if "const" in ov:
            ov_compact.update(ov["const"])
        for k, v in (ov.get("engine") or {}).items():
            if k != "model_id":
                ov_compact[k] = v
        ov_str = json.dumps(ov_compact, ensure_ascii=False) if ov_compact else "default"

        all_ranks, base_ranks_all, all_ms = [], [], []
        for s in sets:
            for st in styles:
                r_cur = data[s]["styles"][st]["rank"]
                r_bas = base_data[s]["styles"][st]["rank"]
                all_ranks.extend(r_cur)
                base_ranks_all.extend(r_bas)
                all_ms.extend(data[s]["styles"][st]["ms"])

        n = len(all_ranks) or 1
        top1 = sum(r == 0 for r in all_ranks) / n
        mrr = _mrr(all_ranks)
        top4 = sum(r is not None and r < 4 for r in all_ranks) / n
        miss = sum(r is None for r in all_ranks) / n
        p50_ms = statistics.median(all_ms) if all_ms else 0.0
        p95_ms = _p95(all_ms)

        if name == base_name:
            fb_str, p_str = "-", "-"
        else:
            fixed = sum(rc == 0 and rb != 0 for rb, rc in zip(base_ranks_all, all_ranks))
            broken = sum(rb == 0 and rc != 0 for rb, rc in zip(base_ranks_all, all_ranks))
            fb_str = f"+{fixed} / -{broken}"
            p_str = f"{_sign_test_p(fixed, broken):.2g}"

        lines.append(
            f"| `{name}` | `{lm_str}` | `{ov_str}` | {top1:.2%} | {mrr:.4f} | {top4:.2%} | {miss:.2%} | "
            f"{p50_ms:.0f} / {p95_ms:.0f} | {fb_str} | {p_str} |"
        )

    lines.append("\n### Per-Set Breakdown (`Top-1 / MRR`)")
    hdr = "| Experiment | " + " | ".join(f"`{s}` (Top-1 / MRR)" for s in sets) + " |"
    sep = "|---|" + "|".join("---:" for _ in sets) + "|"
    lines.extend([hdr, sep])
    for name, data in loaded:
        cells = []
        for s in sets:
            sr = [r for st in styles for r in data[s]["styles"][st]["rank"]]
            t1 = sum(r == 0 for r in sr) / (len(sr) or 1)
            cells.append(f"{t1:.2%} / {_mrr(sr):.4f}")
        lines.append(f"| `{name}` | " + " | ".join(cells) + " |")
    return "\n".join(lines)


def cmd_sweep(args):
    out_dir = os.path.abspath(args.out_dir)
    os.makedirs(out_dir, exist_ok=True)

    base_json = _run_worker(
        os.path.join(out_dir, f"s{args.seed}_c{args.cases}_qwen06b_base.json"),
        args.sets,
        args.styles,
        args.cases,
        args.seed,
        override_dict=None,
        edit=False,
    )

    candidate_paths = []
    models = []
    if args.mlx_8bit and os.path.isdir(args.mlx_8bit):
        models.append(("z01b_8bit", os.path.abspath(args.mlx_8bit)))
    if args.mlx_4bit and os.path.isdir(args.mlx_4bit):
        models.append(("z01b_4bit", os.path.abspath(args.mlx_4bit)))
    if not models:
        sys.exit("Provide at least one existing MLX model folder via --mlx-8bit or --mlx-4bit")

    for tag, model_dir in models:
        for cw in (0.0, 0.25, 0.5, 0.75):
            ov = {"engine": {"model_id": model_dir}, "const": {"COMMIT_WEIGHT": cw}}
            p = _run_worker(
                os.path.join(out_dir, f"s{args.seed}_c{args.cases}_{tag}_cw{int(cw*100):03d}.json"),
                args.sets,
                args.styles,
                args.cases,
                args.seed,
                override_dict=ov,
                edit=False,
            )
            candidate_paths.append(p)

        for cw, nw in ((0.5, 0.3), (0.5, 0.2)):
            ov = {
                "engine": {"model_id": model_dir, "top_k": 120},
                "const": {
                    "COMMIT_WEIGHT": cw,
                    "NGRAM_WEIGHT": nw,
                    "LM_BEAM_ABBREVIATED": 16,
                    "LM_KEEP_ABBREVIATED": 12,
                },
            }
            p = _run_worker(
                os.path.join(
                    out_dir,
                    f"s{args.seed}_c{args.cases}_{tag}_cw{int(cw*100):03d}_nw{int(nw*10):02d}_wide.json",
                ),
                args.sets,
                args.styles,
                args.cases,
                args.seed,
                override_dict=ov,
                edit=False,
            )
            candidate_paths.append(p)

    _summarize_runs(base_json, candidate_paths)
    ledger_md = _build_ledger_markdown([base_json, *candidate_paths])
    ledger_out = os.path.join(out_dir, f"s{args.seed}_sweep_ledger.md")
    with open(ledger_out, "w", encoding="utf-8") as f:
        f.write(ledger_md + "\n")
    print(f"\n{ledger_md}\n\n[sweep] Saved MRR ledger to {ledger_out}", flush=True)

    if args.with_edit:
        edit_base = _run_worker(
            os.path.join(out_dir, f"s{args.seed}_c{args.cases}_edit_qwen06b_base.json"),
            args.sets,
            args.styles,
            args.cases,
            args.seed,
            override_dict=None,
            edit=True,
        )
        edit_cands = []
        best_tag, best_dir = models[0]
        for rtop in (8, 12):
            ov = {
                "engine": {"model_id": best_dir, "top_k": 120},
                "const": {"COMMIT_WEIGHT": 0.5, "RIGHT_LM_TOP": rtop},
            }
            ep = _run_worker(
                os.path.join(out_dir, f"s{args.seed}_c{args.cases}_edit_{best_tag}_rtop{rtop}.json"),
                args.sets,
                args.styles,
                args.cases,
                args.seed,
                override_dict=ov,
                edit=True,
            )
            edit_cands.append(ep)
        _summarize_runs(edit_base, edit_cands)


def cmd_diagnose(args):
    base = json.load(open(args.baseline, encoding="utf-8"))
    cand = json.load(open(args.candidate, encoding="utf-8"))

    lines = ["# Zhiyin-0.1B Error Taxonomy & Iteration Report\n"]
    lines.append(f"- Baseline : `{os.path.basename(args.baseline)}` (`{base.get('run', {}).get('lm', '?')}`)")
    lines.append(f"- Candidate: `{os.path.basename(args.candidate)}` (`{cand.get('run', {}).get('lm', '?')}`)\n")

    bucket_totals = collections.Counter()
    examples_by_bucket = collections.defaultdict(list)

    for set_name in ("ptt", "gsd", "personal"):
        if set_name not in base or set_name not in cand:
            continue
        cases = base[set_name].get("cases")
        lines.append(f"## Set: `{set_name}`")
        lines.append(
            "| style | base top-1 | cand top-1 | delta | base MRR | cand MRR | cand top-4 | p50 ms | +fixed / -broken |"
        )
        lines.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|")
        for style, b_st in base[set_name]["styles"].items():
            if style not in cand[set_name]["styles"]:
                continue
            c_st = cand[set_name]["styles"][style]
            b_ranks, c_ranks = b_st["rank"], c_st["rank"]
            n = len(b_ranks)
            b1 = sum(r == 0 for r in b_ranks) / n
            c1 = sum(r == 0 for r in c_ranks) / n
            c4 = sum(r is not None and r < 4 for r in c_ranks) / n
            fixed = sum(cr == 0 and br != 0 for br, cr in zip(b_ranks, c_ranks))
            broken = sum(br == 0 and cr != 0 for br, cr in zip(b_ranks, c_ranks))
            b_ms = statistics.median(b_st["ms"])
            c_ms = statistics.median(c_st["ms"])
            lines.append(
                f"| `{style}` | {b1:.1%} | {c1:.1%} | {c1 - b1:+.1%} | {_mrr(b_ranks):.4f} | {_mrr(c_ranks):.4f} | "
                f"{c4:.1%} | {b_ms:.0f}->{c_ms:.0f} | +{fixed} / -{broken} |"
            )

            if cases:
                for idx, (br, cr) in enumerate(zip(b_ranks, c_ranks)):
                    if cr != 0:
                        ctx, tgt, *after = cases[idx]
                        tops = c_st["top"][idx] if "top" in c_st and idx < len(c_st["top"]) else []
                        winner = tops[0] if tops else ""
                        bkt = _classify_error(tgt, winner, cr, ctx_len=len(ctx))
                        bucket_totals[bkt] += 1
                        if len(examples_by_bucket[bkt]) < 12:
                            tag = "BROKEN" if br == 0 else "MISS"
                            tail = ctx[-16:].replace("\n", " ")
                            head = "".join(after)[:6].replace("\n", " ")
                            examples_by_bucket[bkt].append(
                                f"[{set_name}/{style}/{tag}] ...{tail}[{tgt}]{head} -> ranked `{winner}` (rank={cr}, top3={tops[:3]})"
                            )
        lines.append("")

    lines.append("## Root-Cause Failure Breakdown (ptt + gsd)")
    tot_err = sum(bucket_totals.values()) or 1
    for bkt, cnt in sorted(bucket_totals.items()):
        lines.append(f"### `{bkt}`: {cnt} cases ({cnt / tot_err:.1%})")
        for ex in examples_by_bucket[bkt]:
            lines.append(f"- {ex}")
        lines.append("")

    report_txt = "\n".join(lines)
    print(report_txt)
    if args.report_out:
        os.makedirs(os.path.dirname(os.path.abspath(args.report_out)), exist_ok=True)
        with open(args.report_out, "w", encoding="utf-8") as f:
            f.write(report_txt)
        print(f"\n[diagnose] Wrote report to {args.report_out}", flush=True)


def cmd_ledger(args):
    md = _build_ledger_markdown(args.runs)
    print(md)
    if args.out:
        os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
        with open(args.out, "w", encoding="utf-8") as f:
            f.write(md + "\n")
        print(f"\n[ledger] Saved to {args.out}", flush=True)


def _profile_student_on_public_cases(model_dir, cases_to_probe, commit_weight=0.5, ngram_weight=0.3):
    """Score (context, after, keys_str, candidates_list, target) directly with
    Zhiyin-0.1B ContextLM + NgramFusion to inspect exact component distributions
    and per-candidate score decompositions."""
    from engine import ngram as ngram_mod
    from engine.lexicon import Lexicon
    from engine.personal import PersonalModel
    from lm import ContextLM

    personal = PersonalModel("")
    lex = Lexicon(personal)
    parts = ngram_mod.load_parts(lex)
    fusion = ngram_mod.NgramFusion(parts, lex) if parts is not None else None
    clm = ContextLM(model_dir, 64, 64, quantize_bits=None)

    margins_top12 = []
    gaps_target = []
    entropies = []
    raw_lms = []
    commits = []
    ngrams = []
    len_diffs_on_miss = []
    detailed = {}

    for key_id, info in cases_to_probe.items():
        ctx, tgt, after, keys_str, pool = info["ctx"], info["tgt"], info["after"], info["keys"], info["pool"]
        cands = list(dict.fromkeys([w for w in pool if w] + [tgt]))
        if len(cands) < 2:
            continue

        clm.reset(ctx)
        if fusion is not None:
            fusion.set_context(ctx)
        symbols = list(keys_str)
        costs = {w: 0 for w in cands}
        keys_lps = fusion.keys_logps(cands, costs, symbols) if (fusion is not None and symbols) else {}
        right_txt = fusion.right_text(after) if (fusion is not None and after) else ""

        lm_total = dict(zip(cands, clm.score_tree(cands, commit_weight=commit_weight)))
        lm_raw = dict(zip(cands, clm.score_tree(cands, commit_weight=0.0)))

        rows = []
        for w in cands:
            raw_lp = float(lm_raw[w])
            cm_lp = (float(lm_total[w]) - raw_lp) / commit_weight if commit_weight > 0 else 0.0
            ng_lp = float(fusion.logp(w)) if fusion is not None else 0.0
            rng_lp = float(fusion.right_logp(w, right_txt)) if (fusion is not None and right_txt) else 0.0
            k_lp = float(keys_lps.get(w, 0.0))
            adj = ngram_weight * ng_lp + (0.6 * rng_lp if right_txt else 0.0) + k_lp
            tot = raw_lp + commit_weight * cm_lp + adj
            n_toks = len(clm.encode_cand(w))
            occ = int(lex.occ.get(w, 0))
            rows.append(
                {
                    "word": w,
                    "total": round(tot, 3),
                    "lm_raw": round(raw_lp, 3),
                    "commit": round(cm_lp, 3),
                    "ngram_adj": round(ngram_weight * ng_lp + (0.6 * rng_lp if right_txt else 0.0), 3),
                    "keys_lp": round(k_lp, 3),
                    "occ": occ,
                    "toks": n_toks,
                }
            )
            raw_lms.append(raw_lp)
            if commit_weight > 0:
                commits.append(cm_lp)
            ngrams.append(ngram_weight * ng_lp)

        rows.sort(key=lambda r: r["total"], reverse=True)
        detailed[key_id] = rows

        s_vals = [r["total"] for r in rows]
        margins_top12.append(s_vals[0] - s_vals[1])
        m_max = max(s_vals)
        probs = [math.exp(v - m_max) for v in s_vals]
        z = sum(probs) or 1.0
        probs = [p / z for p in probs]
        entropies.append(-sum(p * math.log(max(p, 1e-12)) for p in probs))

        tgt_row = next(r for r in rows if r["word"] == tgt)
        best_rival = next(r for r in rows if r["word"] != tgt)
        gaps_target.append(tgt_row["total"] - best_rival["total"])
        if rows[0]["word"] != tgt:
            len_diffs_on_miss.append(len(rows[0]["word"]) - len(tgt))

    stats = {
        "top1_minus_top2_margin": _quantiles_str(margins_top12),
        "target_minus_best_rival": _quantiles_str(gaps_target),
        "candidate_entropy_nats": _quantiles_str(entropies),
        "raw_lm_logp": _quantiles_str(raw_lms),
        "commit_logp": _quantiles_str(commits) if commits else "disabled (cw=0)",
        "weighted_ngram_logp": _quantiles_str(ngrams),
        "winner_minus_target_char_len_on_miss": _quantiles_str(len_diffs_on_miss),
    }
    return stats, detailed


def cmd_advisor_packet(args):
    """Generate the 3-part Experiment Advisor diagnostic packet (public ptt + gsd only)."""
    oracle = json.load(open(args.oracle, encoding="utf-8"))
    student = json.load(open(args.student, encoding="utf-8"))
    rng = random.Random(args.seed)

    # Collect all "Oracle ranked #1 (rank == 0), Student missed (rank != 0)" on public sets ONLY
    disagreements = []
    probe_map = {}

    for set_name in ("ptt", "gsd"):
        if set_name not in oracle or set_name not in student:
            continue
        cases = student[set_name].get("cases") or oracle[set_name].get("cases")
        if not cases:
            continue
        for style, s_st in student[set_name]["styles"].items():
            if style not in oracle[set_name]["styles"]:
                continue
            o_st = oracle[set_name]["styles"][style]
            for idx, (o_r, s_r) in enumerate(zip(o_st["rank"], s_st["rank"])):
                ctx, tgt, *after_l = cases[idx]
                after = after_l[0] if after_l else ""
                s_top = s_st.get("top", [[]])[idx] if idx < len(s_st.get("top", [])) else []
                o_top = o_st.get("top", [[]])[idx] if idx < len(o_st.get("top", [])) else []
                keys_str = s_st.get("keys", [""])[idx] if idx < len(s_st.get("keys", [])) else ""
                winner = s_top[0] if s_top else ""
                key_id = f"{set_name}:{style}:{idx}"

                # Collect up to 240 public cases for empirical score distribution telemetry
                if len(probe_map) < 240 and (s_top or o_top):
                    probe_map[key_id] = {
                        "ctx": ctx,
                        "tgt": tgt,
                        "after": after,
                        "keys": keys_str,
                        "pool": list(dict.fromkeys(list(s_top) + list(o_top) + [tgt])),
                    }

                if o_r == 0 and s_r != 0:
                    bkt = _classify_error(tgt, winner, s_r, ctx_len=len(ctx))
                    disagreements.append(
                        {
                            "key_id": key_id,
                            "set": set_name,
                            "style": style,
                            "idx": idx,
                            "bucket": bkt,
                            "ctx": ctx,
                            "tgt": tgt,
                            "after": after,
                            "keys": keys_str,
                            "student_rank": s_r,
                            "student_top": s_top,
                            "oracle_top": o_top,
                        }
                    )

    # Stratified sampling of `args.num_cases` (default 40) across failure buckets & styles
    by_bkt = collections.defaultdict(list)
    for item in disagreements:
        by_bkt[item["bucket"]].append(item)
    for items in by_bkt.values():
        rng.shuffle(items)

    picked = []
    bkt_keys = sorted(by_bkt.keys())
    while len(picked) < args.num_cases and any(by_bkt.values()):
        for bk in bkt_keys:
            if by_bkt[bk] and len(picked) < args.num_cases:
                it = by_bkt[bk].pop()
                picked.append(it)
                probe_map[it["key_id"]] = {
                    "ctx": it["ctx"],
                    "tgt": it["tgt"],
                    "after": it["after"],
                    "keys": it["keys"],
                    "pool": list(dict.fromkeys(list(it["student_top"]) + list(it["oracle_top"]) + [it["tgt"]])),
                }

    dist_stats, detailed_scores = ({}, {})
    if args.student_model and os.path.isdir(args.student_model):
        print(f"[advisor-packet] Profiling 0.1B score distributions on {len(probe_map)} cases...", flush=True)
        dist_stats, detailed_scores = _profile_student_on_public_cases(
            args.student_model, probe_map, commit_weight=args.commit_weight, ngram_weight=args.ngram_weight
        )

    out_lines = [
        "# Zhiyin-0.1B Diagnostic Packet for Experiment Advisor",
        "",
        "## 1. Model Architecture, Loss / Temperature Specification, and Score Distributions",
        "",
        "### Architecture & Capacity Gap",
        "- Student: `Zhiyin-0.1B` (`103,044,864` params, `Qwen3ForCausalLM`, `tie_word_embeddings=True`)",
        "  - `num_hidden_layers=12` (Minitron-kept from `Qwen3-0.6B-Base`: `[0, 1, 2, 3, 4, 5, 6, 16, 18, 19, 20, 27]`)",
        "  - `hidden_size=768`, `intermediate_size=1792`, `num_attention_heads=8`, `num_key_value_heads=4`, `head_dim=128`",
        "  - `vocab_size=32,768` closed Qwen3 sub-BPE (`0..32765` BPE tokens, `32766` `<|endoftext|>`, `32767` `<|commit|>`)",
        "- Teacher (v1): `Qwen/Qwen3-4B-Base` (~39x parameter gap; next iteration candidates: `Qwen/Qwen4-35B-A3B` Apache-2.0, `DeepSeek-V3.2` MIT, `Kimi-K2` Modified-MIT)",
        "",
        "### Current Loss & Temperature Formulation (v1)",
        "- Stage 1 (475M tokens, 4D block-causal document packing + 35% compound-safe `<|commit|>` truncation):",
        "  `L_stage1 = 0.25 * CE(student, y) + 0.75 * (T^2) * KL(softmax(teacher / T) || softmax(student / T))` with `T = 2.0`.",
        "- Stage 2 (300k Zhuyin confusion sets x 2 epochs, 4D candidate-trie Tree-Attention):",
        "  - Candidate score: `S(c) = log P_lm(c + right_ctx | left_ctx) + cw * log P_lm(<|commit|> | left_ctx + c) + 0.3 * log P_ngram(c) + log P_typing(keys | c)` (`cw = 0.5`)",
        "  - `L_rank = -log_softmax(S_student / T_s)[target] + 0.15 * relu(0.5 - (commit_target - mean(commit_rivals)))`, `T_s = 1.0`",
        "  - `L_kd   = (T_t^2) * KL(softmax(S_teacher / T_t) || softmax(S_student / T_t))`, `T_t = 1.5`",
        "  - `L_total = 0.65 * L_rank + 0.35 * L_kd + 0.15 * CE_context_anchor`",
        "",
    ]

    if args.stage1_done and os.path.exists(args.stage1_done):
        out_lines.append(f"- Stage 1 Summary: `{json.dumps(json.load(open(args.stage1_done)), ensure_ascii=False)}`")
    if args.stage2_done and os.path.exists(args.stage2_done):
        out_lines.append(f"- Stage 2 Summary: `{json.dumps(json.load(open(args.stage2_done)), ensure_ascii=False)}`")
    out_lines.append("")

    if dist_stats:
        out_lines.append("### Empirical Student Score Distribution Telemetry (Public Dev Confusion Sets)")
        for k, v in dist_stats.items():
            out_lines.append(f"- `{k}`: {v}")
        out_lines.append("")

    # Bucket summary table
    bkt_cnt = collections.Counter(d["bucket"] for d in disagreements)
    out_lines.append(
        f"## 2. Bad Cases Where Oracle Ranked #1 (`rank=0`) and Zhiyin-0.1B Missed (`total={len(disagreements)}`, showing `{len(picked)}` stratified)"
    )
    out_lines.append("")
    out_lines.append("| Failure Bucket | Total Oracle-Win Cases | Share |")
    out_lines.append("|---|---:|---:|")
    tot_d = len(disagreements) or 1
    for bk, cnt in sorted(bkt_cnt.items()):
        out_lines.append(f"| `{bk}` | {cnt} | {cnt / tot_d:.1%} |")
    out_lines.append("")

    for i, it in enumerate(picked, 1):
        ctx_disp = it["ctx"][-90:].replace("\n", " / ")
        after_disp = it["after"][:10].replace("\n", " ")
        out_lines.append(
            f"### Case {i:02d} [{it['set']} / {it['style']}] (`{it['bucket']}`)"
        )
        out_lines.append(
            f"- Context (`len={len(it['ctx'])}`): `{ctx_disp}` **[{it['tgt']}]** `{after_disp}`"
        )
        out_lines.append(
            f"- Typed keys: `{it['keys']}` | Oracle rank: `0` (top3={it['oracle_top'][:3]}) | "
            f"0.1B rank: `{it['student_rank']}` (top3={it['student_top'][:3]})"
        )
        rows = detailed_scores.get(it["key_id"])
        if rows:
            out_lines.append("  - 0.1B Score Breakdown (`total = lm_raw + cw*commit + ngram_adj + keys_lp`):")
            for r in rows[:5]:
                mark = " <-- TARGET" if r["word"] == it["tgt"] else ""
                out_lines.append(
                    f"    - `{r['word']}`: total=`{r['total']:+.3f}` "
                    f"(lm=`{r['lm_raw']:+.3f}`, commit=`{r['commit']:+.3f}`, ng=`{r['ngram_adj']:+.3f}`, "
                    f"keys=`{r['keys_lp']:+.3f}`, occ={r['occ']}, bpe_toks={r['toks']}){mark}"
                )
        out_lines.append("")

    out_lines.append("## 3. Experiment Review Ledger")
    out_lines.append("")
    ledger_inputs = args.ledger_runs if args.ledger_runs else [args.oracle, args.student]
    out_lines.append(_build_ledger_markdown(ledger_inputs))
    out_lines.append("")

    packet_txt = "\n".join(out_lines)
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as f:
        f.write(packet_txt)
    print(f"[advisor-packet] Wrote {len(picked)} stratified bad cases + telemetry + MRR ledger to {args.out}", flush=True)


def _levenshtein(a, b):
    if a == b:
        return 0
    if not a:
        return len(b)
    if not b:
        return len(a)
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i] + [0] * len(b)
        for j, cb in enumerate(b, 1):
            cur[j] = min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (0 if ca == cb else 1))
        prev = cur
    return prev[-1]


def _draw_long_ptt_clauses(lexicon, min_chars=7, max_chars=16):
    import collision_stats as cs
    import engine as eg
    import modern_corpus as mc
    import typing_eval as te

    path = os.path.join(mc.PTT, "test.jsonl")
    found = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            post = json.loads(line)
            if post["year"] < te.PTT_FROM_YEAR:
                continue
            text = post["title"] + "\n" + post["body"]
            typed = mc.TITLE_MARKS.sub(lambda m: " " * len(m.group()), post["title"]) + "\n" + post["body"]
            inserted = [m.span() for m in te.PTT_INSERTED.finditer(typed)]
            bracketed = [m.span() for m in te.BRACKETED.finditer(typed)]
            clauses = [m for m in mc.CLAUSE.finditer(typed) if mc.CJK.search(m.group())]
            for i, m in enumerate(clauses):
                clause = m.group()
                if not (min_chars <= len(clause) <= max_chars and all(map(cs.is_cjk, clause)) and eg.is_traditional(clause)):
                    continue
                if m.start() < len(post["title"]):
                    continue
                if any(s < m.end() and m.start() < e for s, e in inserted):
                    continue
                if any(s < m.start() and m.end() < e for s, e in bracketed):
                    continue
                if te.LABEL_END.match(typed, m.end()):
                    continue
                if te.KANA.search(typed, max(0, m.start() - te.KANA_BEFORE), m.end() + te.KANA_AFTER):
                    continue
                before = clauses[i - 1].group() if i else None
                after = clauses[i + 1].group() if i + 1 < len(clauses) else None
                found.append((text, m.start(), clause, (before, clause, after)))
    in_train = te.windows_in_train({w for *_, w in found})
    return [(text, start, lexicon.segment(clause)) for text, start, clause, w in found if w not in in_train]


def _draw_long_gsd_clauses(lexicon, min_chars=7, max_chars=16):
    import itertools
    import re
    import collision_stats as cs
    import context_eval as ce
    import engine as eg
    import typing_eval as te

    out = []
    cjk_run = re.compile(f"[{te.CJK_CHARS}]+")
    for path in te.GSD_FILES:
        for sent in ce.read_conllu(path):
            forms = [form for form, _ in sent]
            text = "".join(forms)
            boundaries = set(itertools.accumulate(map(len, forms), initial=0))
            for m in cjk_run.finditer(text):
                clause = m.group()
                if (
                    min_chars <= len(clause) <= max_chars
                    and m.start() in boundaries
                    and m.end() in boundaries
                    and all(map(cs.is_cjk, clause))
                    and eg.is_traditional(clause)
                ):
                    words = lexicon.segment(clause)
                    if all(w in lexicon.readings for w in words):
                        out.append((text, m.start(), words))
    return out


def cmd_long_clauses(args):
    """Benchmark 7-16 character whole clauses in `tones` (and/or `full`) style,
    reporting Sentence Top-1, MRR, Top-4, Character Accuracy (1 - CER), Missing,
    Keystroke p50/p95 ms, and diagnostic miss examples."""
    import gc
    import engine as eg
    import typing_eval as te

    lexicon = te.Lexicon()
    styles = [s.strip() for s in args.styles.split(",") if s.strip()]
    sets_cases = {}
    for set_name in [s.strip() for s in args.sets.split(",") if s.strip()]:
        if set_name == "ptt":
            pool = _draw_long_ptt_clauses(lexicon, args.min_chars, args.max_chars)
        elif set_name == "gsd":
            pool = _draw_long_gsd_clauses(lexicon, args.min_chars, args.max_chars)
        else:
            sys.exit(f"Unsupported long-clauses set {set_name!r} (use ptt,gsd)")
        cases = te.sample(pool, args.cases, args.seed, lexicon, edit=False)
        avg_len = sum(len(c.target) for c in cases) / max(1, len(cases))
        print(f"[long-clauses] {set_name}: drew {len(cases)} clauses from {len(pool)} (mean len = {avg_len:.1f} chars)", flush=True)
        sets_cases[set_name] = cases

    specs = [
        ("no_lm_freq", {"engine": {"use_lm": False, "ngram_fusion": False}}),
        ("qwen06b_b8", {}),
    ]
    if args.model:
        m_abs = os.path.abspath(args.model)
        specs.append(("z01b_b8", {"engine": {"model_id": m_abs}, "const": {"COMMIT_WEIGHT": args.commit_weight}}))
        specs.append(
            (
                "z01b_b16",
                {
                    "engine": {"model_id": m_abs, "top_k": 120},
                    "const": {"COMMIT_WEIGHT": args.commit_weight, "LM_BEAM": 16, "LM_KEEP": 12},
                },
            )
        )

    orig_consts = {k: getattr(eg.tuning, k) for k in ("COMMIT_WEIGHT", "LM_BEAM", "LM_KEEP", "NGRAM_WEIGHT")}
    all_res = collections.defaultdict(dict)

    for label, ov in specs:
        for k, v in orig_consts.items():
            setattr(eg.tuning, k, v)
        for k, v in (ov.get("const") or {}).items():
            setattr(eg.tuning, k, v)
        eng_kw = {"ngram_fusion": True, **(ov.get("engine") or {})}
        personal = eg.PersonalModel(os.devnull + ".none")
        engine = eg.Engine(personal, **eng_kw)
        print(f"[long-clauses] Running {label} ({ov or 'default'})...", flush=True)

        for set_name, cases in sets_cases.items():
            st_out = {}
            for st in styles:
                ranks, mss, char_edits, char_totals, tops, keys_l = [], [], 0, 0, [], []
                for case in cases:
                    te.start_typing(engine, case.context, case.prev, "")
                    keys = te.STYLES[st](case.reading)
                    ranked = []
                    for k_idx in range(1, len(keys) + 1):
                        ranked, timing = engine.rank(keys[:k_idx])
                        mss.append(timing["total"])
                    r = ranked.index(case.target) if case.target in ranked else None
                    ranks.append(r)
                    pred = ranked[0] if ranked else ""
                    char_edits += _levenshtein(case.target, pred)
                    char_totals += len(case.target)
                    tops.append(ranked[:3])
                    keys_l.append("".join(keys))
                st_out[st] = {
                    "rank": ranks,
                    "ms": mss,
                    "char_acc": 1.0 - (char_edits / max(1, char_totals)),
                    "top": tops,
                    "keys": keys_l,
                }
            all_res[set_name][label] = st_out
        del engine
        gc.collect()

    for k, v in orig_consts.items():
        setattr(eg.tuning, k, v)

    md = [f"# Medium/Long Clause Benchmark (`{args.min_chars}-{args.max_chars}` chars, seed={args.seed})\n"]
    for set_name, cases in sets_cases.items():
        avg_l = sum(len(c.target) for c in cases) / max(1, len(cases))
        md.append(f"## Set: `{set_name}_long` ({len(cases)} whole clauses, mean `{avg_l:.1f}` chars)")
        md.append("| Style | Config | Sent Top-1 | Char Acc (1-CER) | Sent MRR | Sent Top-4 | Missing | Key p50 / p95 ms |")
        md.append("|---|---|---:|---:|---:|---:|---:|---:|")
        for st in styles:
            for label, _ in specs:
                d = all_res[set_name][label][st]
                rks = d["rank"]
                n = len(rks) or 1
                t1 = sum(r == 0 for r in rks) / n
                t4 = sum(r is not None and r < 4 for r in rks) / n
                ms_l = d["ms"]
                miss = sum(r is None for r in rks) / n
                md.append(
                    f"| `{st}` | `{label}` | {t1:.1%} | {d['char_acc']:.2%} | {_mrr(rks):.4f} | "
                    f"{t4:.1%} | {miss:.1%} | {statistics.median(ms_l):.0f} / {_p95(ms_l):.0f} |"
                )
        # Print diagnostic misses on the strongest model
        last_lbl = specs[-1][0]
        for st in styles:
            d_last = all_res[set_name][last_lbl][st]
            d_q06 = all_res[set_name]["qwen06b_b8"][st]
            misses = [i for i, r in enumerate(d_last["rank"]) if r != 0]
            if misses:
                md.append(f"\n### `{set_name}_long` / `{st}` sample misses on `{last_lbl}` ({len(misses)}/{len(cases)}):")
                for idx in misses[:8]:
                    c = cases[idx]
                    r_01 = d_last["rank"][idx]
                    r_06 = d_q06["rank"][idx]
                    pred01 = d_last["top"][idx][0] if d_last["top"][idx] else "(none)"
                    pred06 = d_q06["top"][idx][0] if d_q06["top"][idx] else "(none)"
                    ctx_tail = c.context[-16:].replace("\n", " ")
                    md.append(
                        f"- ...{ctx_tail}**[{c.target}]** -> `{last_lbl}`=`{pred01}` (rank={r_01}) | `0.6B`=`{pred06}` (rank={r_06})"
                    )
        md.append("")

    txt = "\n".join(md)
    print("\n" + txt, flush=True)
    if args.out:
        os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
        with open(args.out, "w", encoding="utf-8") as f:
            f.write(txt + "\n")
        print(f"[long-clauses] Wrote report to {args.out}", flush=True)


def cmd_blind(args):
    out_dir = os.path.abspath(args.out_dir)
    os.makedirs(out_dir, exist_ok=True)
    styles = "full,first,lastfull,mixedT,butlast,tones"
    sets = "ptt,gsd,personal"

    ov = json.loads(args.override) if args.override else {}
    ov.setdefault("engine", {})["model_id"] = os.path.abspath(args.model)

    for edit in (False, True):
        suffix = "_edit" if edit else ""
        b_path = _run_worker(
            os.path.join(out_dir, f"blind_s0_c{args.cases}{suffix}_qwen06b.json"),
            sets,
            styles,
            args.cases,
            0,
            override_dict=None,
            edit=edit,
        )
        c_path = _run_worker(
            os.path.join(out_dir, f"blind_s0_c{args.cases}{suffix}_zhiyin01b.json"),
            sets,
            styles,
            args.cases,
            0,
            override_dict=ov,
            edit=edit,
        )
        _summarize_runs(b_path, [c_path])
        print("\n" + _build_ledger_markdown([b_path, c_path]) + "\n", flush=True)


def main():
    ap = argparse.ArgumentParser(description="Evaluate, diagnose, and iterate on Zhiyin-0.1B.")
    sub = ap.add_subparsers(dest="cmd", required=True)

    p_sw = sub.add_parser("sweep", help="Dev-set (seed 1) sweep over quantization, COMMIT_WEIGHT, and beam width")
    p_sw.add_argument("--mlx-8bit", help="Path to 8-bit MLX Zhiyin-0.1B folder")
    p_sw.add_argument("--mlx-4bit", help="Path to 4-bit MLX Zhiyin-0.1B folder")
    p_sw.add_argument("--sets", default="ptt,gsd,personal")
    p_sw.add_argument("--styles", default="tones,full,butlast,first")
    p_sw.add_argument("--cases", type=int, default=200)
    p_sw.add_argument("--seed", type=int, default=1)
    p_sw.add_argument("--with-edit", action="store_true")
    p_sw.add_argument("--out-dir", default=DEFAULT_OUT_DIR)
    p_sw.set_defaults(func=cmd_sweep)

    p_dg = sub.add_parser("diagnose", help="Bucket remaining misses & regressions into actionable v2 training targets")
    p_dg.add_argument("baseline", help="Baseline worker JSON (e.g. Qwen3-0.6B)")
    p_dg.add_argument("candidate", help="Candidate worker JSON (e.g. Zhiyin-0.1B)")
    p_dg.add_argument("--report-out", default=os.path.join(DEFAULT_OUT_DIR, "v1_error_taxonomy.md"))
    p_dg.set_defaults(func=cmd_diagnose)

    p_lg = sub.add_parser("ledger", help="Render Top-1 + MRR + Top-4 + Latency comparison ledger across runs")
    p_lg.add_argument("runs", nargs="+", help="Two or more typing_eval worker JSON outputs (first is baseline)")
    p_lg.add_argument("--out", default=os.path.join(DEFAULT_OUT_DIR, "experiment_ledger.md"))
    p_lg.set_defaults(func=cmd_ledger)

    p_ap = sub.add_parser(
        "advisor-packet",
        help="Generate 3-part Experiment Advisor diagnostic packet (score distributions + 30-50 bad cases + MRR ledger)",
    )
    p_ap.add_argument("--oracle", required=True, help="High-capacity reference/Oracle typing_eval JSON (ptt, gsd)")
    p_ap.add_argument("--student", required=True, help="Zhiyin-0.1B typing_eval JSON on the same cases")
    p_ap.add_argument("--student-model", help="Optional local MLX folder of Zhiyin-0.1B for exact component profiling")
    p_ap.add_argument("--commit-weight", type=float, default=0.5)
    p_ap.add_argument("--ngram-weight", type=float, default=0.3)
    p_ap.add_argument("--num-cases", type=int, default=40, help="Stratified bad cases to include (default: 40)")
    p_ap.add_argument("--stage1-done", help="Optional path to STAGE1_DONE.json")
    p_ap.add_argument("--stage2-done", help="Optional path to STAGE2_DONE.json")
    p_ap.add_argument("--ledger-runs", nargs="*", help="Optional list of all experiment JSONs for Section 3 ledger")
    p_ap.add_argument("--seed", type=int, default=42)
    p_ap.add_argument("--out", default=os.path.join(DEFAULT_OUT_DIR, "advisor_packet.md"))
    p_ap.set_defaults(func=cmd_advisor_packet)

    p_bl = sub.add_parser("blind", help="Held-out seed 0 full 300-case x 6-style benchmark (normal + --edit)")
    p_bl.add_argument("--model", required=True, help="Selected MLX Zhiyin-0.1B folder")
    p_bl.add_argument("--override", default='{"const": {"COMMIT_WEIGHT": 0.5}}')
    p_bl.add_argument("--cases", type=int, default=300)
    p_bl.add_argument("--out-dir", default=DEFAULT_OUT_DIR)
    p_bl.set_defaults(func=cmd_blind)

    p_lc = sub.add_parser("long-clauses", help="Benchmark 7-16 char medium/long clauses in tones/full styles")
    p_lc.add_argument("--model", help="MLX Zhiyin-0.1B folder to compare against no-LM and Qwen3-0.6B")
    p_lc.add_argument("--sets", default="ptt,gsd")
    p_lc.add_argument("--styles", default="tones,full")
    p_lc.add_argument("--min-chars", type=int, default=7)
    p_lc.add_argument("--max-chars", type=int, default=16)
    p_lc.add_argument("--cases", type=int, default=50)
    p_lc.add_argument("--seed", type=int, default=1)
    p_lc.add_argument("--commit-weight", type=float, default=0.0)
    p_lc.add_argument("--out", default=os.path.join(DEFAULT_OUT_DIR, "long_clauses_report.md"))
    p_lc.set_defaults(func=cmd_long_clauses)

    args = ap.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
