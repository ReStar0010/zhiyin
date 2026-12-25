#!/usr/bin/env python3
"""Benchmark whole-string / CLI / technical English detection and Chinese false-alarm rate.

Evaluates two things side by side:
  1. English string recall & keystroke-by-keystroke post-separator stability
     across conversational phrases, CLI commands with flags, and hyphen/slash/dot
     technical terms typed directly in Zhuyin mode (without pressing Shift).
  2. Chinese false-alarm ("stolen") rate and Top-1 accuracy across held-out
     PTT and UD GSD Chinese clauses in 8 styles (`first`, `butlast`, `full`,
     `tones`, `mixedT`, `lastfull`, `toned_first`, `toned_last`) plus
     per-keystroke mid-typing `tones` prefixes, ensuring English detection does
     not hijack real Chinese typing.

Usage:
  .venv/bin/python evals/english_phrase_eval.py [--chinese-cases 100] [--seed 0]
"""

import argparse
import os
import statistics
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
for _sub in ("zhiyin", "evals"):
    _p = os.path.join(ROOT, _sub)
    if _p not in sys.path:
        sys.path.insert(0, _p)

import engine as eg  # noqa: E402
import typing_eval as te  # noqa: E402

CONVERSATIONAL_CASES = [
    ("我剛剛想說 ", "i mean"),
    ("順帶一提，", "by the way"),
    ("這題 ", "i dont know"),
    ("你可以幫我 ", "let me check"),
    ("我覺得 ", "sounds good"),
    ("", "how are you"),
    ("謝謝，", "thank you very much"),
    ("老實說 ", "to be honest"),
    ("在我看來，", "in my opinion"),
    ("沒關係，", "no problem"),
    ("舉例來說，", "for example"),
    ("明天見，", "see you tomorrow"),
    ("順便問一下 ", "what do you think"),
    ("等我一下，", "give me a second"),
    ("結果發現 ", "it works out of the box"),
    ("先這樣，", "have a nice day"),
    ("我也不確定 ", "im not sure"),
    ("這應該 ", "makes sense"),
    ("簡而言之，", "long story short"),
    ("換句話說，", "in other words"),
    ("原則上 ", "as soon as possible"),
    ("這只是 ", "proof of concept"),
    ("目前還是 ", "work in progress"),
    ("我們走 ", "evaluation first"),
    ("我也要跟 ", "project key"),
]

CLI_CASES = [
    ("先跑一下 ", "git status"),
    ("記得 ", "git commit -m"),
    ("切分支用 ", "git checkout -b main"),
    ("推上去 ", "git push origin main"),
    ("查看差異 ", "git diff --stat"),
    ("裝套件 ", "pip install mlx-lm"),
    ("跑測試 ", "python3 -m unittest"),
    ("啟動環境 ", "docker compose up -d"),
    ("看紀錄 ", "tail -f train.log"),
    ("建資料夾 ", "mkdir -p build/dist"),
    ("檢查連接埠 ", "lsof -i"),
    ("同步檔案 ", "rsync -avz"),
    ("刪除暫存 ", "rm -rf build/cache"),
    ("編譯腳本 ", "bash -n release/build.sh"),
    ("安裝工具 ", "brew install uv"),
    ("跑前端 ", "npm run dev"),
    ("更新套件 ", "cargo build --release"),
    ("查行程 ", "ps aux"),
    ("複製設定 ", "cp config.json.example config.json"),
    ("開連線 ", "ssh meow2.csie.ntu.edu.tw"),
    ("打包檔案 ", "tar -xzf data.tar.gz"),
    ("看磁碟 ", "df -h /tmp2"),
    ("下載權重 ", "curl -fslo model.gguf"),
    ("設定權限 ", "chmod +x install.sh"),
    ("查詢版本 ", "python3 --version"),
]

TECH_SYMBOL_CASES = [
    ("編碼請用 ", "utf-8"),
    ("部署走 ", "ci/cd"),
    ("授權改成 ", "gpl-3.0-or-later"),
    ("上游是 ", "apache-2.0"),
    ("架構是 ", "x86-64"),
    ("這個 ", "llama.cpp"),
    ("前端用 ", "next.js"),
    ("執行環境是 ", "node.js"),
    ("模型用 ", "qwen3-0.6b-base"),
    ("先看 ", "readme.md"),
    ("請改 ", "ime/server.py"),
    ("路徑在 ", "/opt/zhiyin"),
    ("執行 ", "./install.sh"),
    ("版本號 ", "v0.2.1"),
    ("演算法 ", "sha-256"),
    ("這套 ", "mlx-lm"),
    ("打開 ", "localhost"),
    ("比較 ", "a/b testing"),
    ("這個 ", "end-to-end"),
    ("採用 ", "state-of-the-art"),
    ("支援 ", "out-of-the-box"),
    ("寫進 ", "config.json"),
    ("做個 ", "trade-off"),
    ("設為 ", "read-only"),
    ("跑在 ", "apple silicon"),
]


def _norm_en(s: str) -> str:
    return s.lower().replace("'", "")


def _is_ascii_candidate(s: str) -> bool:
    return bool(s) and s.isascii() and any(ch.isalpha() for ch in s)


def eval_english_suite(engine):
    categories = [
        ("conversational", CONVERSATIONAL_CASES),
        ("cli_commands", CLI_CASES),
        ("tech_symbols", TECH_SYMBOL_CASES),
    ]
    cat_stats = {}
    all_ms = []
    misses = []
    prefix_hits = 0
    prefix_total = 0

    for cat_name, cases in categories:
        top1 = 0
        top4 = 0
        c_phits = 0
        c_ptot = 0
        for ctx, phrase in cases:
            # Verify all characters map through DACHEN (except '+' in chmod +x if not in DACHEN)
            if any(ch not in eg.DACHEN for ch in phrase):
                raise ValueError(f"Test phrase {phrase!r} contains non-DACHEN key")
            syms = [eg.DACHEN[ch] for ch in phrase]
            engine.set_context(ctx)

            # Find first separator index (' ', '-', '/', '.')
            sep_idx = next((i for i, ch in enumerate(phrase) if ch in " -/."), None)
            ranked = []
            for k in range(1, len(syms) + 1):
                ranked, timing = engine.rank(syms[:k])
                all_ms.append(timing["total"])
                if sep_idx is not None and (k - 1) >= sep_idx:
                    c_ptot += 1
                    prefix_total += 1
                    expected_pref = _norm_en(phrase[:k])
                    if ranked and _norm_en(ranked[0]) == expected_pref:
                        c_phits += 1
                        prefix_hits += 1

            norm_tgt = _norm_en(phrase)
            norm_ranked = [_norm_en(w) for w in ranked]
            if norm_ranked and norm_ranked[0] == norm_tgt:
                top1 += 1
            else:
                misses.append((cat_name, ctx, phrase, ranked[:3]))
            if norm_tgt in norm_ranked[:4]:
                top4 += 1

        n = len(cases)
        cat_stats[cat_name] = {
            "n": n,
            "top1": top1,
            "top4": top4,
            "prefix_acc": (c_phits / c_ptot) if c_ptot else 0.0,
        }

    return cat_stats, (prefix_hits / max(1, prefix_total)), all_ms, misses


def eval_chinese_false_alarms(engine, n_cases: int, seed: int):
    lexicon = te.Lexicon()
    extra_styles = {
        "toned_first": lambda r: list(r[0]) + [s[0] for s in r[1:]],
        "toned_last": lambda r: [s[0] for s in r[:-1]] + list(r[-1]),
    }
    style_fns = {**{st: te.STYLES[st] for st in ("first", "butlast", "full", "tones", "mixedT", "lastfull")}, **extra_styles}
    styles = ("first", "butlast", "full", "tones", "mixedT", "lastfull", "toned_first", "toned_last")
    report = {}
    stolen_examples = []
    mid_stolen = 0
    mid_total = 0

    for set_name, loader in (("ptt", te.ptt_candidates), ("gsd", te.gsd_candidates)):
        cases = te.sample(loader(lexicon), n_cases, seed, lexicon, edit=False)
        for st in styles:
            top1 = 0
            stolen = 0
            for c in cases:
                te.start_typing(engine, c.context, c.prev, "")
                keys = style_fns[st](c.reading)
                if st == "tones":
                    ranked = []
                    for k in range(1, len(keys) + 1):
                        ranked, _ = engine.rank(keys[:k])
                        mid_total += 1
                        if ranked and _is_ascii_candidate(ranked[0]):
                            mid_stolen += 1
                            if k < len(keys):
                                raw_k = "".join(eg.KEY_OF[s] for s in keys[:k])
                                stolen_examples.append((set_name, "tones_mid", c.target, raw_k, ranked[0]))
                else:
                    ranked, _ = engine.rank(keys)
                if ranked and ranked[0] == c.target:
                    top1 += 1
                if ranked and _is_ascii_candidate(ranked[0]):
                    stolen += 1
                    raw = "".join(eg.KEY_OF[s] for s in keys)
                    stolen_examples.append((set_name, st, c.target, raw, ranked[0]))
            report[(set_name, st)] = {
                "n": len(cases),
                "top1": top1,
                "stolen": stolen,
            }
    return report, stolen_examples, mid_stolen, mid_total


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--chinese-cases", type=int, default=80, help="Cases per Chinese set (ptt, gsd)")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    # Replace '+' in chmod test if '+' is not in unshifted DACHEN
    global CLI_CASES
    CLI_CASES = [
        (ctx, phr.replace("chmod +x install.sh", "chmod 755 install.sh"))
        for ctx, phr in CLI_CASES
    ]

    import engine.core as eng_core_mod

    personal = eg.PersonalModel(os.devnull + ".none")
    orig_msg = eng_core_mod.MESSAGES
    eng_core_mod.MESSAGES = ""
    try:
        engine = eg.Engine(personal, ngram_fusion=True)
    finally:
        eng_core_mod.MESSAGES = orig_msg
    # Seed realistic personal English casing terms
    engine.english = {
        "rust": "Rust",
        "mlx": "MLX",
        "macos": "macOS",
        "github": "GitHub",
        "gguf": "GGUF",
        "zhiyin": "Zhiyin",
    }

    cat_stats, pref_acc, en_ms, misses = eval_english_suite(engine)
    zh_report, stolen_ex, mid_stolen, mid_total = eval_chinese_false_alarms(engine, args.chinese_cases, args.seed)

    print("=== 1. Whole-String & Technical English Recall ===")
    tot_n = sum(v["n"] for v in cat_stats.values())
    tot_t1 = sum(v["top1"] for v in cat_stats.values())
    tot_t4 = sum(v["top4"] for v in cat_stats.values())
    for cat, st in cat_stats.items():
        print(
            f"  {cat:16s}: Top-1 = {st['top1']:2d}/{st['n']:2d} ({st['top1']/st['n']:6.1%}) | "
            f"Top-4 = {st['top4']:2d}/{st['n']:2d} ({st['top4']/st['n']:6.1%}) | "
            f"Post-sep Keystroke Stability = {st['prefix_acc']:6.1%}"
        )
    p50 = statistics.median(en_ms) if en_ms else 0.0
    p95 = statistics.quantiles(en_ms, n=20)[-1] if len(en_ms) >= 2 else p50
    print(
        f"  {'OVERALL':16s}: Top-1 = {tot_t1:2d}/{tot_n:2d} ({tot_t1/tot_n:6.1%}) | "
        f"Top-4 = {tot_t4:2d}/{tot_n:2d} ({tot_t4/tot_n:6.1%}) | "
        f"Post-sep Stability = {pref_acc:6.1%} | Key p50/p95 = {p50:.1f}/{p95:.1f} ms"
    )
    if misses:
        print(f"\n  Sample English misses ({len(misses)} total):")
        for cat, ctx, phr, top3 in misses[:12]:
            print(f"    [{cat}] {ctx!r} + {phr!r} -> {top3}")

    print("\n=== 2. Chinese Typing Accuracy & English False-Alarm ('Stolen') Check ===")
    zh_tot = sum(v["n"] for v in zh_report.values())
    zh_t1 = sum(v["top1"] for v in zh_report.values())
    zh_st = sum(v["stolen"] for v in zh_report.values())
    for (sname, st), v in zh_report.items():
        print(
            f"  {sname:4s} / {st:8s}: Chinese Top-1 = {v['top1']:3d}/{v['n']:3d} ({v['top1']/v['n']:6.1%}) | "
            f"Stolen by English = {v['stolen']:2d}/{v['n']:3d} ({v['stolen']/v['n']:5.1%})"
        )
    print(
        f"  {'OVERALL CHINESE':15s}: Top-1 = {zh_t1:3d}/{zh_tot:3d} ({zh_t1/zh_tot:6.1%}) | "
        f"Stolen by English = {zh_st:2d}/{zh_tot:3d} ({zh_st/zh_tot:5.2%}) | "
        f"Mid-keystroke tones stolen = {mid_stolen}/{mid_total} ({mid_stolen/max(1, mid_total):5.2%})"
    )
    if stolen_ex:
        print(f"\n  Stolen Chinese examples ({len(stolen_ex)}):")
        for sname, st, tgt, raw, got in stolen_ex[:12]:
            print(f"    [{sname}/{st}] target={tgt!r} (keys={raw!r}) -> stolen by {got!r}")


if __name__ == "__main__":
    main()
