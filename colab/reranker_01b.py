#!/usr/bin/env python3
"""Zhiyin-0.1B (Option A): Qwen3-architecture pruning, Taiwan vocab trimming,
token-aligned Teacher KD, and Zhuyin confusion-set Tree-Rerank training.

Produces a standard ~103M-parameter Qwen3ForCausalLM checkpoint (vocab=32768,
12 layers, hidden=768, intermediate=1792, heads=8, kv_heads=4, head_dim=128)
that loads natively in:
  - macOS MLX: tools/quantize_mlx.py and zhiyin/lm.py (ContextLM tree_forward)
  - Linux/Windows/Colab llama.cpp: convert_hf_to_gguf.py and zhiyin/llama_lm.py

Token 32766 is <|endoftext|> (EOS / position-0 sink) and 32767 is <|commit|>
(end-of-candidate boundary completeness token, scored optionally via
engine/tuning.py's COMMIT_WEIGHT).
"""

import collections
import glob
import hashlib
import json
import math
import multiprocessing
import os
import random
import re
import shutil
import sys
import time

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
for _sub in ("zhiyin", "tools", "evals"):
    _p = os.path.join(REPO_ROOT, _sub)
    if _p not in sys.path:
        sys.path.insert(0, _p)

COMMIT_TOKEN = "<|commit|>"
EOS_TOKEN = "<|endoftext|>"
PTT_REV = "3b42347ee67a350a2109e3416c896c4700eeaa9d"
PTT_URL = f"https://huggingface.co/datasets/yuhuanstudio/PTT-pretrain-zhtw/resolve/{PTT_REV}/ppt_pretrain.json"

CJK_RE = re.compile(r"[\u3400-\u4dbf\u4e00-\u9fff]")
CJK_RUN_RE = re.compile(r"[\u3400-\u4dbf\u4e00-\u9fff]{6,}")
KANA_RE = re.compile(r"[\u3040-\u30ff]")
URL_RE = re.compile(r"(?:https?://|www\.)\S+")
ANSI_RE = re.compile(r"\x1b\[[0-9;]*[A-Za-z]")
SIMP_ONLY = set("这们为个时来会说对还经国学体实机发动与关过现问无从当进种开让没点给后见")
TRAD_ONLY = set("這們為個時來會說對還經國學體實機發動與關過現問無從當進種開讓沒點給後見")
SAFE_1CHAR_PARTICLES = set("的了嗎吧呢啊喔哦啦嘛著得和與或但而把被讓給在從到向對跟比是為有沒不很太最更都也還又就才只再先卻")

# Strict Taiwan Mandarin purity filters: reject HK Cantonese vernacular,
# Mainland/translationese terms, Big5-gateway glyph artifacts (産/説), and SEO/ecommerce spam.
CANTONESE_RE = re.compile(r"嘅|唔係|係唔|咗|啲|乜嘢|冇|嚟|喺|咁樣|畀|睇見|靚仔")
MAINLAND_RE = re.compile(
    r"[産説]|軟件|網絡|視頻|服務器|內存|硬盤|鼠標|程序員|知識[產産]權|人工智能|"
    r"在線|移動設備|默認|菜單|代碼|數組|字符串|創建|用戶體驗|通過測算|"
    r"中新網|新華社|人民網|公安局|黨委|政協|人民幣|微信號|支付寶|淘寶"
)
NOISE_RE = re.compile(
    r"跳到主文|部落格全站分類|延伸閱讀|加入最愛|回首頁|版權所有|轉載請註明|發信站|批踢踢實業坊|"
    r"來自:|編輯:|包養|娛樂城|百家樂|運彩|二胎|借款|當[舖鋪]|免留車|外約|av基地|春光影院|"
    r"價格比價|購物中心|加入購物車|超值加購|免運費|商品規格|客服專線"
)
TW_HOST_RE = re.compile(
    r"(?:\.tw$|"
    r"(?:^|\.)(?:udn\.com|ettoday\.net|storm\.mg|tvbs\.com|setn\.com|ctwant\.com|"
    r"pansci\.asia|vocus\.cc|hackmd\.io|pixnet\.net|mobile01\.com|dcard\.tw|gamer\.com\.tw)$)",
    re.IGNORECASE,
)
BAD_URL_RE = re.compile(r"(?:\.cn$|\.hk$|/gate/big5/|^big5\.|xuite\.net)", re.IGNORECASE)
MD_IMG_RE = re.compile(r"!\[[^\]]*\]\([^)]*\)")
MD_LINK_RE = re.compile(r"\[([^\]]+)\]\([^)]*\)")
MW_CONV_RE = re.compile(r"-\{(?:[^|{}]*\|)?([^{}|]+)\}-")


def _load_causal_lm(model_id_or_dir, dtype, **kwargs):
    from transformers import AutoModelForCausalLM

    try:
        return AutoModelForCausalLM.from_pretrained(model_id_or_dir, dtype=dtype, **kwargs)
    except TypeError:
        return AutoModelForCausalLM.from_pretrained(model_id_or_dir, torch_dtype=dtype, **kwargs)


def _safe_run_boundaries(words):
    """Indices k in 0..len(words) of `words` (a segmented CJK run) where a cut
    does not slice between two adjacent 1-char non-particle characters (which
    are usually an unsegmented OOV compound like 手|遊 or a personal name)."""
    ok = {0, len(words)}
    for k in range(1, len(words)):
        left, right = words[k - 1], words[k]
        if len(left) >= 2 or len(right) >= 2 or left in SAFE_1CHAR_PARTICLES or right in SAFE_1CHAR_PARTICLES:
            ok.add(k)
    return ok


# Representative probe string matching llama.cpp convert_hf_to_gguf.py's chktxt
# patterns (contractions, whitespace, numbers, punctuation, CJK, Cyrillic, emoji)
# in case convert_hf_to_gguf.py is not yet extracted when building the vocab.
DEFAULT_GGUF_CHKTXT = (
    "Hello, world! 's 't 're 've 'm 'll 'd\n\n  \t 12345 67.89 "
    "\"quotes\" (parens) [brackets] {braces} @#$%^&*+-=_~`|\\/<>? "
    "你好世界！繁體中文測試。Привет мир! こんにちは \U0001f680\U0001f389\U0001f44d\r\n"
)


def _healable_prev(ch):
    return ch != " " and not ("\u3400" <= ch <= "\u9fff" or "\uf900" <= ch <= "\ufaff")


def is_clean_tw(text, min_chars=36, max_chars=900, require_prose_punct=False):
    if not (min_chars <= len(text) <= max_chars):
        return False
    cjk_cnt = len(CJK_RE.findall(text))
    if cjk_cnt < min_chars * 0.50:
        return False
    if KANA_RE.search(text) or NOISE_RE.search(text) or CANTONESE_RE.search(text) or MAINLAND_RE.search(text):
        return False
    if "“" in text or "”" in text:
        return False
    t_cnt = sum(1 for ch in text if ch in TRAD_ONLY)
    s_cnt = sum(1 for ch in text if ch in SIMP_ONLY)
    if s_cnt > 0 and s_cnt * 25 > max(t_cnt, 1):
        return False
    if require_prose_punct:
        punct = text.count("，") + text.count("。") + text.count("？") + text.count("！") + text.count("；")
        if punct < max(2, len(text) // 55):
            return False
    return True


# ---------------------------------------------------------------------------
# 1. Leak-free Taiwan + English corpus preparation
# ---------------------------------------------------------------------------


def build_eval_blocklist(repo_root=REPO_ROOT):
    """8-byte hashes of >=6-char CJK runs in UD GSD and held-out PTT test.jsonl,
    so no evaluation sentence leaks into pretraining or rerank fine-tuning."""
    blocked = set()
    gsd_dir = os.path.join(repo_root, "data", "ud_gsd")
    for name in ("zh_gsd-ud-dev.conllu", "zh_gsd-ud-test.conllu"):
        path = os.path.join(gsd_dir, name)
        if not os.path.exists(path):
            continue
        cur = []
        with open(path, encoding="utf-8") as f:
            for line in f:
                if line.startswith("# text = "):
                    txt = line[len("# text = "):].strip()
                    for m in CJK_RUN_RE.finditer(txt):
                        blocked.add(hashlib.blake2b(m.group().encode(), digest_size=8).digest())
                elif not line.strip() and cur:
                    txt = "".join(cur)
                    for m in CJK_RUN_RE.finditer(txt):
                        blocked.add(hashlib.blake2b(m.group().encode(), digest_size=8).digest())
                    cur.clear()
                elif line and not line.startswith("#"):
                    parts = line.split("\t")
                    if len(parts) > 1 and "-" not in parts[0] and "." not in parts[0]:
                        cur.append(parts[1])
    ptt_test = os.path.join(repo_root, "data", "corpora", "ptt", "test.jsonl")
    if os.path.exists(ptt_test):
        with open(ptt_test, encoding="utf-8") as f:
            for line in f:
                row = json.loads(line)
                for field in (row.get("title", ""), row.get("body", "")):
                    for m in CJK_RUN_RE.finditer(field):
                        if len(m.group()) >= 10:
                            blocked.add(hashlib.blake2b(m.group().encode(), digest_size=8).digest())
    return blocked


def _is_leaked(text, blocked, min_len=10):
    for m in CJK_RUN_RE.finditer(text):
        s = m.group()
        if len(s) >= min_len:
            h = hashlib.blake2b(s.encode(), digest_size=8).digest()
            if h in blocked:
                return True
    return False


def _clean_ptt_post(raw_text):
    """Extract clean natural body + title from a raw PTT post while keeping
    punctuation and inline English terms."""
    import modern_corpus as mc

    # Exact 5% held-out check used by tools/modern_corpus.py prepare():
    if hashlib.sha1(raw_text.encode()).digest()[0] < 13:
        return None
    title, body = mc.title_and_body(raw_text)
    body = ANSI_RE.sub("", URL_RE.sub(" ", body))
    # Strip PTT footer / push-comment metadata lines
    cleaned_lines = []
    for seg in re.split(r"※ 發信站:|※ 文章網址:|※ 編輯:", body)[0].splitlines():
        seg = seg.strip()
        if not seg or seg.startswith((": ", "※", "→ ", "推 ", "噓 ")):
            continue
        cleaned_lines.append(seg)
    text = " ".join(cleaned_lines)
    text = re.sub(r" {2,}", " ", text).strip()
    if title:
        clean_t = mc.TITLE_MARKS.sub("", URL_RE.sub("", title)).strip()
        if clean_t and CJK_RE.search(clean_t):
            text = f"{clean_t}\n{text}" if text else clean_t
    return text


def _clean_wiki_markdown(md_text):
    """Strip MediaWiki/Markdown syntax from zetavg/zh-tw-wikipedia into clean prose paragraphs."""
    if not md_text or len(md_text) < 350 or md_text.lstrip().startswith(("#REDIRECT", "#重新導向")):
        return []
    out = []
    for raw_para in md_text.split("\n\n"):
        p = raw_para.strip()
        if not p or p.startswith(("#", "|", "*", "-", ">", ":", "!", "{", "}")):
            continue
        if "\n|" in p or "\n*" in p or "\n-" in p:
            continue
        p = MD_IMG_RE.sub("", p)
        p = MD_LINK_RE.sub(r"\1", p)
        p = MW_CONV_RE.sub(r"\1", p)
        p = p.replace("**", "").replace("__", "")
        p = re.sub(r"\s+", " ", p).strip()
        if 55 <= len(p) <= 850:
            out.append(p)
    return out


def _iter_hf_parquet_shards(repo_id, prefix, max_shards, tmp_dir):
    """Download one Parquet shard at a time via huggingface_hub, yield row dicts,
    and remove the temporary shard immediately so disk usage stays <450 MB."""
    import pyarrow.parquet as pq
    from huggingface_hub import HfApi, hf_hub_download

    api = HfApi()
    info = api.dataset_info(repo_id, files_metadata=False)
    shards = sorted(
        s.rfilename for s in (info.siblings or [])
        if s.rfilename.startswith(prefix) and s.rfilename.endswith(".parquet")
    )[:max_shards]

    os.makedirs(tmp_dir, exist_ok=True)
    for idx, rfile in enumerate(shards):
        local_p = hf_hub_download(
            repo_id=repo_id,
            filename=rfile,
            repo_type="dataset",
            local_dir=tmp_dir,
        )
        try:
            pf = pq.ParquetFile(local_p)
            for batch in pf.iter_batches(batch_size=4096):
                cols = batch.to_pydict()
                keys = list(cols.keys())
                n_rows = len(cols[keys[0]]) if keys else 0
                for i in range(n_rows):
                    yield {k: cols[k][i] for k in keys}
        finally:
            try:
                os.remove(local_p)
            except OSError:
                pass
            shutil.rmtree(os.path.join(tmp_dir, ".cache"), ignore_errors=True)


def prepare_corpora(
    cache_dir,
    repo_root=REPO_ROOT,
    target_chars=750_000_000,
    val_docs=4000,
    en_share=0.09,
    seed=42,
):
    """Assemble a 7-domain leak-free Taiwan Traditional Chinese + English corpus:
      1. ptt           : PTT 95% train split (colloquial Taiwan forum posts + inline English)
      2. tw_c4         : yentinglin-zh_TW_c4 (.tw & TW media/tech/blog prose)
      3. tw_cc         : liswei/common-crawl-zhtw (2023 .tw & TW media/tech/blog prose)
      4. wiki_tw       : zetavg/zh-tw-wikipedia (zh-tw rendered prose, GSD-deduped)
      5. colloquial_tw : adi-gov-tw Taiwan-Tongues (CC0) + Dcard + Wikinews zh-tw
      6. chat_tw       : yentinglin/TaiwanChat (strictly Taiwan-native workplace/coding Q&A)
      7. en_tech       : wikimedia/wikipedia en (English prose & technical terms)
    """
    # If pre-collected corpus exists in data/corpora/tw_rerank_01b, reuse it directly
    precollected_dir = os.path.join(repo_root, "data", "corpora", "tw_rerank_01b")
    for candidate_dir in ([cache_dir] if os.path.abspath(cache_dir) == os.path.abspath(precollected_dir) else [cache_dir, precollected_dir]):
        tr_p = os.path.join(candidate_dir, "train_texts.jsonl")
        va_p = os.path.join(candidate_dir, "val_texts.jsonl")
        me_p = os.path.join(candidate_dir, "corpora_meta.json")
        if os.path.exists(tr_p) and os.path.exists(va_p) and os.path.exists(me_p):
            with open(me_p, encoding="utf-8") as f:
                meta = json.load(f)
            if meta.get("actual_chars", 0) >= int(target_chars * 0.75):
                print(f"[corpora] Reusing corpus in {candidate_dir}: {meta}", flush=True)
                return tr_p, va_p, meta

    os.makedirs(cache_dir, exist_ok=True)
    train_out = os.path.join(cache_dir, "train_texts.jsonl")
    val_out = os.path.join(cache_dir, "val_texts.jsonl")
    meta_out = os.path.join(cache_dir, "corpora_meta.json")
    tmp_dl = os.path.join(cache_dir, "_tmp_shards")

    import csv
    import urllib.request
    from urllib.parse import urlparse
    from huggingface_hub import hf_hub_download
    import modern_corpus as mc

    rng = random.Random(seed)
    blocked = build_eval_blocklist(repo_root)
    print(f"[corpora] Eval leak blocklist loaded ({len(blocked):,} spans)", flush=True)

    docs = []
    seen = set()
    counts = collections.Counter()
    doc_counts = collections.Counter()
    total_chars = 0
    tw_budget = int(target_chars * (1.0 - en_share))

    def add_doc(text, source, check_tw=True, require_prose_punct=False):
        nonlocal total_chars
        if check_tw and not is_clean_tw(text, require_prose_punct=require_prose_punct):
            return False
        if _is_leaked(text, blocked, min_len=6 if source in ("wiki_tw", "colloquial_tw") else 10):
            return False
        norm_head = re.sub(r"\s+", "", text[:110])
        h = hashlib.blake2b(norm_head.encode(), digest_size=8).digest()
        if h in seen:
            return False
        seen.add(h)
        docs.append({"text": text, "source": source})
        counts[source] += len(text)
        doc_counts[source] += 1
        total_chars += len(text)
        return True

    # --- 1) PTT 95% training split (~32% of TW budget) ---
    local_ptt_json = os.path.join(repo_root, "data", "corpora", "ptt", "ppt_pretrain.json")
    ptt_json = local_ptt_json if os.path.exists(local_ptt_json) else os.path.join(cache_dir, "ppt_pretrain.json")
    if not os.path.exists(ptt_json):
        print(f"[corpora 1/7] Downloading PTT raw JSON to {ptt_json}...", flush=True)
        urllib.request.urlretrieve(PTT_URL, ptt_json + ".part")
        os.replace(ptt_json + ".part", ptt_json)

    ptt_cap = int(tw_budget * 0.34)
    print(f"[corpora 1/7] Extracting PTT 95% train split (cap {ptt_cap/1e6:.1f}M chars)...", flush=True)
    for raw in mc.posts(ptt_json):
        if counts["ptt"] >= ptt_cap:
            break
        cleaned = _clean_ptt_post(raw)
        if not cleaned:
            continue
        for start in range(0, min(len(cleaned), 2400), 750):
            chunk = cleaned[start : start + 750].strip()
            if len(chunk) >= 40:
                add_doc(chunk, "ptt", check_tw=True, require_prose_punct=False)
    print(f"   -> ptt: {doc_counts['ptt']:,} docs, {counts['ptt']/1e6:.1f}M chars", flush=True)

    # --- 2) Colloquial Taiwan Spoken & Dcard & Wikinews (~3% of TW budget, high density) ---
    print("[corpora 2/7] Collecting Taiwan-Tongues (MODA CC0), Dcard, and Wikinews zh-TW...", flush=True)
    try:
        tsv_p = hf_hub_download("adi-gov-tw/Taiwan-Tongues-ASR-CE-dataset-zhtw-sample", "train.tsv", repo_type="dataset", local_dir=tmp_dl)
        utt_buf = []
        with open(tsv_p, encoding="utf-8") as f:
            reader = csv.DictReader(f, delimiter="\t")
            for row in reader:
                s = (row.get("sentence") or "").strip()
                if len(s) >= 8 and not NOISE_RE.search(s):
                    utt_buf.append(s)
                    if sum(len(x) for x in utt_buf) >= 120:
                        add_doc("\n".join(utt_buf), "colloquial_tw", check_tw=True)
                        utt_buf.clear()
        os.remove(tsv_p)
    except Exception as e:
        print(f"   Warning: Taiwan-Tongues skipped ({e})", flush=True)

    try:
        dc_p = hf_hub_download("iddle/dcard_conversations", "instruction_output_data.json", repo_type="dataset", local_dir=tmp_dl)
        for row in json.load(open(dc_p, encoding="utf-8")):
            title = (row.get("instruction") or "").strip()
            body = (row.get("output") or "").strip()
            combined = f"{title}\n{body}".strip() if title else body
            if 40 <= len(combined) <= 850:
                add_doc(combined, "colloquial_tw", check_tw=True)
        os.remove(dc_p)
    except Exception as e:
        print(f"   Warning: Dcard skipped ({e})", flush=True)

    try:
        for row in _iter_hf_parquet_shards("erhwenkuo/wikinews-zhtw", "20231001/train-", 1, tmp_dl):
            txt = MW_CONV_RE.sub(r"\1", (row.get("text") or "").strip())
            for start in range(0, min(len(txt), 2400), 750):
                chunk = txt[start : start + 750].strip()
                if len(chunk) >= 55:
                    add_doc(chunk, "colloquial_tw", check_tw=True, require_prose_punct=True)
    except Exception as e:
        print(f"   Warning: Wikinews skipped ({e})", flush=True)
    print(f"   -> colloquial_tw: {doc_counts['colloquial_tw']:,} docs, {counts['colloquial_tw']/1e6:.1f}M chars", flush=True)

    # --- 3) Taiwan-rendered Wikipedia (zetavg/zh-tw-wikipedia, ~16% of TW budget) ---
    wiki_cap = int(tw_budget * 0.16)
    print(f"[corpora 3/7] Extracting zetavg/zh-tw-wikipedia prose (cap {wiki_cap/1e6:.1f}M chars)...", flush=True)
    try:
        for row in _iter_hf_parquet_shards("zetavg/zh-tw-wikipedia", "data/train-", 14, tmp_dl):
            if counts["wiki_tw"] >= wiki_cap:
                break
            for para in _clean_wiki_markdown(row.get("markdown") or "")[:4]:
                add_doc(para, "wiki_tw", check_tw=True, require_prose_punct=True)
                if counts["wiki_tw"] >= wiki_cap:
                    break
    except Exception as e:
        print(f"   Warning: zetavg/zh-tw-wikipedia skipped ({e})", flush=True)
    print(f"   -> wiki_tw: {doc_counts['wiki_tw']:,} docs, {counts['wiki_tw']/1e6:.1f}M chars", flush=True)

    # --- 4) TaiwanChat (strict Taiwan-native workplace / coding / writing Q&A, ~8% of TW budget) ---
    chat_cap = int(tw_budget * 0.08)
    print(f"[corpora 4/7] Filtering Taiwan-native workplace & tech turns from TaiwanChat (cap {chat_cap/1e6:.1f}M chars)...", flush=True)
    try:
        for row in _iter_hf_parquet_shards("yentinglin/TaiwanChat", "data/train-", 3, tmp_dl):
            if counts["chat_tw"] >= chat_cap:
                break
            msgs = row.get("messages")
            if isinstance(msgs, str):
                continue
            if not isinstance(msgs, list):
                continue
            turns = []
            for m in msgs[:4]:
                if isinstance(m, dict):
                    c = (m.get("content") or "").strip()
                    if c:
                        turns.append(c)
            joined = "\n".join(turns)
            for start in range(0, min(len(joined), 1600), 800):
                chunk = joined[start : start + 800].strip()
                if 50 <= len(chunk) <= 850:
                    add_doc(chunk, "chat_tw", check_tw=True, require_prose_punct=True)
    except Exception as e:
        print(f"   Warning: TaiwanChat skipped ({e})", flush=True)
    print(f"   -> chat_tw: {doc_counts['chat_tw']:,} docs, {counts['chat_tw']/1e6:.1f}M chars", flush=True)

    # --- 5) Taiwan .tw Web Prose from yentinglin-zh_TW_c4 (~24% of TW budget) ---
    c4_cap = int(tw_budget * 0.25)
    print(f"[corpora 5/7] Extracting .tw & TW media/blog prose from yentinglin-zh_TW_c4 (cap {c4_cap/1e6:.1f}M chars)...", flush=True)
    try:
        for row in _iter_hf_parquet_shards("botp/yentinglin-zh_TW_c4", "data/train-", 24, tmp_dl):
            if counts["tw_c4"] >= c4_cap:
                break
            url = row.get("url") or ""
            host = (urlparse(url).hostname or "").lower()
            if BAD_URL_RE.search(host) or BAD_URL_RE.search(url) or not TW_HOST_RE.search(host):
                continue
            txt = (row.get("text") or "").strip()
            if len(txt) < 80:
                continue
            paras = [p.strip() for p in txt.splitlines() if len(p.strip()) >= 45]
            buf, buf_len = [], 0
            for p in paras[:8]:
                if buf_len + len(p) > 780 and buf:
                    add_doc("\n".join(buf), "tw_c4", check_tw=True, require_prose_punct=True)
                    buf, buf_len = [p], len(p)
                else:
                    buf.append(p)
                    buf_len += len(p) + 1
            if buf:
                add_doc("\n".join(buf), "tw_c4", check_tw=True, require_prose_punct=True)
    except Exception as e:
        print(f"   Warning: yentinglin-zh_TW_c4 skipped ({e})", flush=True)
    print(f"   -> tw_c4: {doc_counts['tw_c4']:,} docs, {counts['tw_c4']/1e6:.1f}M chars", flush=True)

    # --- 6) Modern 2023 Taiwan .tw Web Prose from liswei/common-crawl-zhtw (remaining TW budget) ---
    cc_need = max(0, tw_budget - sum(counts.values()))
    if cc_need > 0:
        print(f"[corpora 6/7] Extracting 2023 .tw prose from liswei/common-crawl-zhtw (cap {cc_need/1e6:.1f}M chars)...", flush=True)
        try:
            for row in _iter_hf_parquet_shards("liswei/common-crawl-zhtw", "data/train-", 16, tmp_dl):
                if counts["tw_cc"] >= cc_need:
                    break
                url = row.get("url") or ""
                host = (urlparse(url).hostname or "").lower()
                if BAD_URL_RE.search(host) or BAD_URL_RE.search(url) or not TW_HOST_RE.search(host):
                    continue
                txt = (row.get("text") or "").strip()
                paras = [p.strip() for p in txt.splitlines() if len(p.strip()) >= 45]
                buf, buf_len = [], 0
                for p in paras[:8]:
                    if buf_len + len(p) > 780 and buf:
                        add_doc("\n".join(buf), "tw_cc", check_tw=True, require_prose_punct=True)
                        buf, buf_len = [p], len(p)
                    else:
                        buf.append(p)
                        buf_len += len(p) + 1
                if buf:
                    add_doc("\n".join(buf), "tw_cc", check_tw=True, require_prose_punct=True)
        except Exception as e:
            print(f"   Warning: common-crawl-zhtw skipped ({e})", flush=True)
    print(f"   -> tw_cc: {doc_counts['tw_cc']:,} docs, {counts['tw_cc']/1e6:.1f}M chars", flush=True)

    # --- 7) English prose & technical Wikipedia for code-switching retention ---
    en_need = int(max(total_chars, 1) * (en_share / max(1e-6, 1.0 - en_share)))
    if en_need > 0:
        print(f"[corpora 7/7] Extracting English prose/tech from wikimedia/wikipedia (cap {en_need/1e6:.1f}M chars)...", flush=True)
        try:
            for row in _iter_hf_parquet_shards("wikimedia/wikipedia", "20231101.en/train-00002", 1, tmp_dl):
                if counts["en"] >= en_need:
                    break
                txt = (row.get("text") or "").strip()
                if len(txt) < 120:
                    continue
                for para in txt.split("\n\n")[:3]:
                    para = para.strip()[:780]
                    if len(para) >= 80 and sum(c.isascii() for c in para) > len(para) * 0.92:
                        add_doc(para, "en", check_tw=False)
                    if counts["en"] >= en_need:
                        break
        except Exception as e:
            print(f"   Warning: English wikipedia skipped ({e})", flush=True)
    print(f"   -> en: {doc_counts['en']:,} docs, {counts['en']/1e6:.1f}M chars", flush=True)

    shutil.rmtree(tmp_dl, ignore_errors=True)
    rng.shuffle(docs)
    val_n = min(val_docs, max(200, len(docs) // 50))
    val_split = docs[:val_n]
    train_split = docs[val_n:]

    for path, split in ((train_out, train_split), (val_out, val_split)):
        with open(path + ".tmp", "w", encoding="utf-8") as f:
            for item in split:
                f.write(json.dumps(item, ensure_ascii=False) + "\n")
        os.replace(path + ".tmp", path)

    meta = {
        "target_chars": target_chars,
        "actual_chars": total_chars,
        "train_docs": len(train_split),
        "val_docs": len(val_split),
        "chars_by_source": dict(counts),
        "docs_by_source": dict(doc_counts),
        "seed": seed,
    }
    with open(meta_out, "w", encoding="utf-8") as f:
        json.dump(meta, f, ensure_ascii=False, indent=2)
    print(f"[corpora] Done: {json.dumps(meta, ensure_ascii=False, indent=2)}", flush=True)
    return train_out, val_out, meta


# ---------------------------------------------------------------------------
# 2. Closed 32,768 Sub-BPE Tokenizer induced from Qwen3
# ---------------------------------------------------------------------------


def _extract_gguf_chktxt(converter_path):
    """Extract `chktxt` literal from llama.cpp's convert_hf_to_gguf.py if available."""
    if not converter_path or not os.path.exists(converter_path):
        return DEFAULT_GGUF_CHKTXT
    import ast

    src = open(converter_path, encoding="utf-8").read()
    tree = ast.parse(src)
    for node in ast.walk(tree):
        if isinstance(node, ast.Assign):
            for tgt in node.targets:
                if isinstance(tgt, ast.Name) and tgt.id == "chktxt":
                    try:
                        val = ast.literal_eval(node.value)
                        if isinstance(val, str) and len(val) > 20:
                            return val + "\n" + DEFAULT_GGUF_CHKTXT
                    except Exception:
                        pass
    return DEFAULT_GGUF_CHKTXT


def build_closed_sub_bpe(
    base_model_dir,
    train_jsonl,
    out_dir,
    repo_root=REPO_ROOT,
    vocab_size=32768,
    max_scan_docs=300_000,
    gguf_converter_path=None,
):
    """Induce an ancestor-closed ByteLevel BPE of size `vocab_size` (32,766 BPE
    tokens + <|endoftext|> + <|commit|>) from Qwen3's tokenizer.

    Guarantees:
      1. 1-to-1 token alignment with Qwen3-0.6B/1.7B/4B on all kept tokens.
      2. Full 256-byte fallback (no <unk>).
      3. Preserves convert_hf_to_gguf.py's `chktxt` tokenization hash ("qwen2").
    """
    assert vocab_size % 64 == 0 and vocab_size >= 4096
    bpe_target = vocab_size - 2  # reserve vocab_size-2 for EOS, vocab_size-1 for COMMIT
    os.makedirs(out_dir, exist_ok=True)
    map_path = os.path.join(out_dir, "vocab_map.json")
    if os.path.exists(map_path) and os.path.exists(os.path.join(out_dir, "tokenizer.json")):
        with open(map_path, encoding="utf-8") as f:
            vmap = json.load(f)
        if vmap.get("vocab_size") == vocab_size:
            print(f"[vocab] Reusing cached {vocab_size}-token sub-BPE in {out_dir}", flush=True)
            return vmap

    import tokenizers
    from engine.lexicon import Lexicon, is_traditional
    from engine.personal import PersonalModel
    from lm import Tokenizer

    tok_json_path = os.path.join(base_model_dir, "tokenizer.json")
    with open(tok_json_path, encoding="utf-8") as f:
        tok_obj = json.load(f)
    with open(os.path.join(base_model_dir, "tokenizer_config.json"), encoding="utf-8") as f:
        tok_cfg = json.load(f)

    orig_vocab = tok_obj["model"]["vocab"]  # piece -> orig_id
    id_to_piece = {i: p for p, i in orig_vocab.items()}
    orig_merges = tok_obj["model"]["merges"]
    assert len(orig_vocab) - len(orig_merges) == 256

    parents = {}
    parsed_merges = []
    for rank, m in enumerate(orig_merges):
        a, b = m.split(" ") if isinstance(m, str) else (m[0], m[1])
        c = a + b
        parents[c] = (a, b, rank)
        parsed_merges.append((a, b, c))

    base_pieces = [p for p in orig_vocab if p not in parents]
    assert len(base_pieces) == 256

    orig_tok = tokenizers.Tokenizer.from_file(tok_json_path)

    # Collect mandatory & frequency-ranked pieces
    kept = set()

    def closure_needed(piece):
        need = []
        stack = [piece]
        seen_local = set()
        while stack:
            cur = stack.pop()
            if cur in kept or cur in seen_local:
                continue
            seen_local.add(cur)
            need.append(cur)
            if cur in parents:
                a, b, _ = parents[cur]
                stack.append(a)
                stack.append(b)
        return need

    for p in base_pieces:
        kept.add(p)

    # Keep exact tokens produced on llama.cpp's pre-tokenizer probe string
    chktxt = _extract_gguf_chktxt(gguf_converter_path)
    for tid in orig_tok.encode(chktxt, add_special_tokens=False).ids:
        if tid in id_to_piece:
            kept.update(closure_needed(id_to_piece[tid]))

    # Score tokens from zhiyin lexicon + core English/code BPE priors + training corpus
    from engine.english import DEV_ENGLISH_WORDS, ENGLISH_STOPWORDS

    freq = collections.Counter()
    lex = Lexicon(PersonalModel(""))
    lex_tids = set()
    for word in lex.readings:
        if is_traditional(word):
            # High mandatory weight guarantees 100% of Zhiyin's Traditional Chinese lexicon tokens are kept
            w_weight = 5000 + int(50 * math.log1p(lex.occ.get(word, 0)))
            for tid in orig_tok.encode(word, add_special_tokens=False).ids:
                if tid in id_to_piece:
                    freq[id_to_piece[tid]] += w_weight
                    lex_tids.add(tid)
            # Also space-prefixed form for mixed code-switching text
            if len(word) <= 3:
                for tid in orig_tok.encode(" " + word, add_special_tokens=False).ids:
                    if tid in id_to_piece:
                        freq[id_to_piece[tid]] += max(50, w_weight // 10)
                        lex_tids.add(tid)

    # Prior for Qwen3's top-16384 pure-ASCII BPE tokens (core English, programming keywords, numbers, punctuation)
    for tid in range(min(16384, len(orig_vocab))):
        p = id_to_piece.get(tid)
        if p is not None and all(ord(ch) < 128 or ch in ("Ġ", "Ċ", "ĉ") for ch in p):
            freq[p] += 50 + (16384 - tid) // 96

    # Common code-switching tech/language terms in Taiwan typing
    extra_tech = (
        "rust python javascript typescript golang swift kotlin java cpp cuda pytorch tensorflow "
        "kernel module thread async await struct enum impl trait chrome safari firefox iphone "
        "ipad macbook airpods android windows ubuntu debian arch react vue nextjs node deno "
        "postgres mysql sqlite redis mongodb kubernetes terraform ansible nginx cloudflare "
        "openai anthropic gemini qwen llama colab jupyter tmux nvidia"
    ).split()
    for w in list(DEV_ENGLISH_WORDS) + list(ENGLISH_STOPWORDS) + extra_tech:
        for form in (w, w.capitalize(), w.upper()):
            for prefix in ("", " "):
                for tid in orig_tok.encode(prefix + form, add_special_tokens=False).ids:
                    if tid in id_to_piece:
                        freq[id_to_piece[tid]] += 600

    if train_jsonl and os.path.exists(train_jsonl):
        with open(train_jsonl, encoding="utf-8") as f:
            batch = []
            for idx, line in enumerate(f):
                if idx >= max_scan_docs:
                    break
                batch.append(json.loads(line)["text"])
                if len(batch) >= 2048:
                    for enc in orig_tok.encode_batch(batch, add_special_tokens=False):
                        for tid in enc.ids:
                            if tid in id_to_piece:
                                freq[id_to_piece[tid]] += 1
                    batch.clear()
            if batch:
                for enc in orig_tok.encode_batch(batch, add_special_tokens=False):
                    for tid in enc.ids:
                        if tid in id_to_piece:
                            freq[id_to_piece[tid]] += 1

    # Exclude non-lexicon Simplified-only CJK multi-byte tokens so they don't displace TW/EN vocab
    for p in list(freq.keys()):
        tid = orig_vocab[p]
        if tid not in lex_tids:
            dec = orig_tok.decode([tid])
            if any(ch in SIMP_ONLY for ch in dec) and not any(ch in TRAD_ONLY for ch in dec):
                del freq[p]

    for piece, _ in freq.most_common():
        if len(kept) >= bpe_target:
            break
        need = closure_needed(piece)
        if len(kept) + len(need) <= bpe_target:
            kept.update(need)

    # Pad cleanly to exact `bpe_target` using lowest-ID Qwen3 tokens (ASCII/common subwords)
    if len(kept) < bpe_target:
        for orig_id in range(len(orig_vocab)):
            if len(kept) >= bpe_target:
                break
            piece = id_to_piece[orig_id]
            if piece not in kept:
                need = closure_needed(piece)
                if len(kept) + len(need) <= bpe_target:
                    kept.update(need)

    assert len(kept) == bpe_target, f"Expected {bpe_target} BPE pieces, got {len(kept)}"

    # Order kept pieces by original Qwen3 ID for deterministic mapping
    ordered_pieces = sorted(kept, key=lambda p: orig_vocab[p])
    new_vocab = {p: idx for idx, p in enumerate(ordered_pieces)}
    kept_merges_str = [f"{a} {b}" for a, b, c in parsed_merges if c in new_vocab]
    assert len(new_vocab) - len(kept_merges_str) == 256

    use_list_merges = bool(orig_merges and isinstance(orig_merges[0], list))
    new_tok_obj = dict(tok_obj)
    new_model = dict(tok_obj["model"])
    new_model["vocab"] = new_vocab
    new_model["merges"] = [m.split(" ") for m in kept_merges_str] if use_list_merges else kept_merges_str
    new_tok_obj["model"] = new_model

    eos_id = bpe_target
    commit_id = bpe_target + 1
    new_tok_obj["added_tokens"] = [
        {
            "id": eos_id,
            "content": EOS_TOKEN,
            "single_word": False,
            "lstrip": False,
            "rstrip": False,
            "normalized": False,
            "special": True,
        },
        {
            "id": commit_id,
            "content": COMMIT_TOKEN,
            "single_word": False,
            "lstrip": False,
            "rstrip": False,
            "normalized": False,
            "special": True,
        },
    ]

    with open(os.path.join(out_dir, "tokenizer.json"), "w", encoding="utf-8") as f:
        json.dump(new_tok_obj, f, ensure_ascii=False)
    with open(os.path.join(out_dir, "vocab.json"), "w", encoding="utf-8") as f:
        json.dump(new_vocab, f, ensure_ascii=False)
    with open(os.path.join(out_dir, "merges.txt"), "w", encoding="utf-8") as f:
        f.write("#version: 0.2\n")
        for m in kept_merges_str:
            f.write(m + "\n")

    new_cfg = {
        "add_bos_token": False,
        "add_prefix_space": False,
        "added_tokens_decoder": {
            str(eos_id): {
                "content": EOS_TOKEN,
                "lstrip": False,
                "normalized": False,
                "rstrip": False,
                "single_word": False,
                "special": True,
            },
            str(commit_id): {
                "content": COMMIT_TOKEN,
                "lstrip": False,
                "normalized": False,
                "rstrip": False,
                "single_word": False,
                "special": True,
            },
        },
        "additional_special_tokens": [COMMIT_TOKEN],
        "bos_token": None,
        "clean_up_tokenization_spaces": False,
        "eos_token": EOS_TOKEN,
        "errors": tok_cfg.get("errors", "replace"),
        "model_max_length": 32768,
        "pad_token": EOS_TOKEN,
        "split_special_tokens": False,
        "tokenizer_class": "Qwen2Tokenizer",
        "unk_token": None,
    }
    with open(os.path.join(out_dir, "tokenizer_config.json"), "w", encoding="utf-8") as f:
        json.dump(new_cfg, f, ensure_ascii=False, indent=2)
    with open(os.path.join(out_dir, "special_tokens_map.json"), "w", encoding="utf-8") as f:
        json.dump(
            {"eos_token": EOS_TOKEN, "pad_token": EOS_TOKEN, "additional_special_tokens": [COMMIT_TOKEN]},
            f,
            ensure_ascii=False,
            indent=2,
        )

    # Original Qwen3 EOS ID
    orig_eos_id = None
    for item in tok_obj.get("added_tokens", []):
        if item.get("content") == EOS_TOKEN:
            orig_eos_id = int(item["id"])
            break
    if orig_eos_id is None:
        orig_eos_id = 151643

    kept_orig_ids = [orig_vocab[p] for p in ordered_pieces] + [orig_eos_id]

    # Self-verify roundtrip & alignment
    zy_tok = Tokenizer(out_dir)
    assert zy_tok.eos_token_id == eos_id
    assert zy_tok.commit_token_id == commit_id
    sample_tw = "我們今天去台北吃飯，順便討論這個新功能的設計。加減賺、完全無課金、手機就跳推播！"
    new_ids_tw = zy_tok.encode(sample_tw, add_special_tokens=False)
    orig_ids_tw = orig_tok.encode(sample_tw, add_special_tokens=False).ids
    mapped_back_tw = [kept_orig_ids[i] for i in new_ids_tw]
    assert mapped_back_tw == orig_ids_tw, f"Alignment mismatch on TW sample: {mapped_back_tw} vs {orig_ids_tw}"

    sample_mix = "我們今天去台北吃飯，順便看 Rust 的 kernel module。加減賺、完全無課金、手機就跳推播！"
    new_ids_mix = zy_tok.encode(sample_mix, add_special_tokens=False)
    assert zy_tok._tok.decode(new_ids_mix) == sample_mix, "Roundtrip decode mismatch on mixed sample!"
    orig_ids_mix = orig_tok.encode(sample_mix, add_special_tokens=False).ids
    kept_set = set(kept_orig_ids)
    if all(oid in kept_set for oid in orig_ids_mix):
        assert [kept_orig_ids[i] for i in new_ids_mix] == orig_ids_mix

    new_fast = tokenizers.Tokenizer.from_file(os.path.join(out_dir, "tokenizer.json"))
    chk_orig = [id_to_piece[i] for i in orig_tok.encode(chktxt, add_special_tokens=False).ids]
    chk_new = [ordered_pieces[i] for i in new_fast.encode(chktxt, add_special_tokens=False).ids]
    assert chk_orig == chk_new, "chktxt BPE tokens differed from Qwen3!"

    vmap = {
        "vocab_size": vocab_size,
        "bpe_size": bpe_target,
        "eos_id": eos_id,
        "commit_id": commit_id,
        "orig_eos_id": orig_eos_id,
        "kept_orig_ids": kept_orig_ids,  # length = vocab_size - 1 (excludes <|commit|>)
    }
    with open(map_path, "w", encoding="utf-8") as f:
        json.dump(vmap, f)
    print(
        f"[vocab] Built closed {vocab_size}-token sub-BPE in {out_dir} "
        f"(100% aligned on Taiwan sample & GGUF chktxt!)",
        flush=True,
    )
    return vmap


# ---------------------------------------------------------------------------
# 3. Minitron-style structured pruning: Qwen3-0.6B-Base -> Zhiyin-0.1B (103M)
# ---------------------------------------------------------------------------


def prune_qwen3_to_01b(
    base_model_dir,
    tok_dir,
    train_jsonl,
    out_dir,
    num_layers=12,
    hidden_size=768,
    intermediate_size=1792,
    num_heads=8,
    num_kv_heads=4,
    calib_batches=64,
    calib_batch_size=8,
    calib_seq_len=256,
    device="cuda",
):
    """Structured Minitron pruning of Qwen3-0.6B-Base into a 103M Qwen3ForCausalLM."""
    if os.path.exists(os.path.join(out_dir, "model.safetensors")) and os.path.exists(
        os.path.join(out_dir, "pruned_meta.json")
    ):
        print(f"[prune] Reusing pruned checkpoint at {out_dir}", flush=True)
        return out_dir

    import torch
    import torch.nn.functional as F
    from transformers import AutoModelForCausalLM, Qwen3Config, Qwen3ForCausalLM
    from lm import Tokenizer

    with open(os.path.join(tok_dir, "vocab_map.json"), encoding="utf-8") as f:
        vmap = json.load(f)
    kept_orig_ids = vmap["kept_orig_ids"]  # length 32767
    vocab_size = vmap["vocab_size"]        # 32768
    eos_id = vmap["eos_id"]
    commit_id = vmap["commit_id"]

    zy_tok = Tokenizer(tok_dir)
    use_bf16 = device.startswith("cuda") and torch.cuda.get_device_capability(0)[0] >= 8
    dtype = torch.bfloat16 if use_bf16 else (torch.float16 if device.startswith("cuda") else torch.float32)
    print(f"[prune] Loading base model {base_model_dir} on {device} ({dtype})...", flush=True)
    base = _load_causal_lm(base_model_dir, dtype).to(device)
    base.eval()

    cfg0 = base.config
    L0 = cfg0.num_hidden_layers       # 28
    D0 = cfg0.hidden_size             # 1024
    I0 = cfg0.intermediate_size       # 3072
    H0 = cfg0.num_attention_heads     # 16
    G0 = cfg0.num_key_value_heads     # 8
    dh = getattr(cfg0, "head_dim", D0 // H0)  # 128
    group_q = H0 // G0                # 2
    assert num_heads // num_kv_heads == group_q, "Keeping intact GQA ratio simplifies exact Q-KV pairing"

    # Build calibration token tensor mapped back to original Qwen3 token IDs
    orig_map = torch.tensor(kept_orig_ids, dtype=torch.long)
    calib_seqs = []
    buf = [vmap["orig_eos_id"]]
    with open(train_jsonl, encoding="utf-8") as f:
        for line in f:
            ids = zy_tok.encode(json.loads(line)["text"], add_special_tokens=False)
            buf.extend(kept_orig_ids[i] for i in ids)
            buf.append(vmap["orig_eos_id"])
            while len(buf) >= calib_seq_len:
                calib_seqs.append(buf[:calib_seq_len])
                buf = [vmap["orig_eos_id"]] + buf[calib_seq_len:]
                if len(calib_seqs) >= calib_batches * calib_batch_size:
                    break
            if len(calib_seqs) >= calib_batches * calib_batch_size:
                break

    # Accumulators for importance scores
    bi_scores = torch.zeros(L0, dtype=torch.float64)
    hidden_imp = torch.zeros(D0, dtype=torch.float64)
    kv_group_imp = torch.zeros((L0, G0), dtype=torch.float64)
    mlp_imp = torch.zeros((L0, I0), dtype=torch.float64)

    hooks = []

    def make_block_hook(l_idx):
        def fn(mod, inp, out):
            x_in = inp[0].detach().float()
            x_out = (out[0] if isinstance(out, tuple) else out).detach().float()
            cos = F.cosine_similarity(x_in.reshape(-1, D0), x_out.reshape(-1, D0), dim=-1)
            bi_scores[l_idx] += (1.0 - cos).mean().cpu().item()
            hidden_imp.add_(x_in.abs().mean(dim=(0, 1)).cpu().double())
            hidden_imp.add_(x_out.abs().mean(dim=(0, 1)).cpu().double())
        return fn

    def make_oproj_hook(l_idx, w_o):
        # w_o: [D0, H0 * dh]
        col_norms = w_o.detach().float().norm(dim=0)  # [H0 * dh]
        def fn(mod, inp, _out):
            z = inp[0].detach().float()  # [B, T, H0 * dh]
            weighted = (z.abs().mean(dim=(0, 1)) * col_norms).reshape(G0, group_q * dh)
            kv_group_imp[l_idx] += weighted.sum(dim=-1).cpu().double()
        return fn

    def make_down_hook(l_idx, w_down):
        col_norms = w_down.detach().float().norm(dim=0)  # [I0]
        def fn(mod, inp, _out):
            act = inp[0].detach().float()  # [B, T, I0]
            mlp_imp[l_idx] += (act.abs().mean(dim=(0, 1)) * col_norms).cpu().double()
        return fn

    for l_idx, layer in enumerate(base.model.layers):
        hooks.append(layer.register_forward_hook(make_block_hook(l_idx)))
        hooks.append(layer.self_attn.o_proj.register_forward_hook(make_oproj_hook(l_idx, layer.self_attn.o_proj.weight)))
        hooks.append(layer.mlp.down_proj.register_forward_hook(make_down_hook(l_idx, layer.mlp.down_proj.weight)))

    print(f"[prune] Running Minitron importance calibration ({len(calib_seqs)} sequences)...", flush=True)
    with torch.no_grad():
        for start in range(0, len(calib_seqs), calib_batch_size):
            batch = torch.tensor(calib_seqs[start : start + calib_batch_size], dtype=torch.long, device=device)
            out = base.model(batch)
            hidden_imp.add_(out.last_hidden_state.detach().float().abs().mean(dim=(0, 1)).cpu().double())

    for h in hooks:
        h.remove()

    # Combine activation hidden importance with kept token embedding column norms
    emb_w = base.model.embed_tokens.weight.detach().float()[orig_map.to(device)]  # [32767, D0]
    emb_col_imp = emb_w.abs().mean(dim=0).cpu().double()
    total_hidden_imp = (hidden_imp / hidden_imp.mean()) + (emb_col_imp / emb_col_imp.mean())
    keep_d = torch.topk(total_hidden_imp, k=hidden_size).indices.sort().values  # [768]

    # Select layers: always keep first (0) and last (L0-1), plus top (num_layers-2) interior layers by BI
    interior = list(range(1, L0 - 1))
    interior.sort(key=lambda idx: bi_scores[idx].item(), reverse=True)
    keep_layers = sorted([0, L0 - 1] + interior[: num_layers - 2])
    print(f"[prune] Kept {num_layers}/{L0} layers: {keep_layers}", flush=True)

    new_cfg = Qwen3Config(
        vocab_size=vocab_size,
        hidden_size=hidden_size,
        intermediate_size=intermediate_size,
        num_hidden_layers=num_layers,
        max_window_layers=num_layers,
        num_attention_heads=num_heads,
        num_key_value_heads=num_kv_heads,
        head_dim=dh,
        hidden_act=cfg0.hidden_act,
        max_position_embeddings=32768,
        rms_norm_eps=cfg0.rms_norm_eps,
        rope_theta=getattr(cfg0, "rope_theta", 1_000_000.0),
        tie_word_embeddings=True,
        use_sliding_window=False,
        bos_token_id=eos_id,
        eos_token_id=eos_id,
        pad_token_id=eos_id,
        torch_dtype="bfloat16",
    )
    student = Qwen3ForCausalLM(new_cfg).to(dtype=torch.bfloat16)

    with torch.no_grad():
        keep_d_dev = keep_d.to(device)
        sliced_emb = base.model.embed_tokens.weight[orig_map.to(device)][:, keep_d_dev].to(torch.bfloat16).cpu()
        # Initialize <|commit|> (32767) from average of EOS and clause boundary punctuation
        punct_ids = [zy_tok.encode(ch, add_special_tokens=False)[0] for ch in ("，", "。", "\n")] + [eos_id]
        commit_vec = sliced_emb[punct_ids].float().mean(dim=0).to(torch.bfloat16)
        student.model.embed_tokens.weight[: vocab_size - 1].copy_(sliced_emb)
        student.model.embed_tokens.weight[commit_id].copy_(commit_vec)
        student.model.norm.weight.copy_(base.model.norm.weight[keep_d_dev].to(torch.bfloat16).cpu())

        for new_i, old_i in enumerate(keep_layers):
            src_l = base.model.layers[old_i]
            dst_l = student.model.layers[new_i]

            dst_l.input_layernorm.weight.copy_(src_l.input_layernorm.weight[keep_d_dev].to(torch.bfloat16).cpu())
            dst_l.post_attention_layernorm.weight.copy_(
                src_l.post_attention_layernorm.weight[keep_d_dev].to(torch.bfloat16).cpu()
            )

            # Top KV groups & paired query heads
            keep_g = torch.topk(kv_group_imp[old_i], k=num_kv_heads).indices.sort().values.tolist()
            kv_idx = [g * dh + o for g in keep_g for o in range(dh)]
            q_idx = [g * group_q * dh + o for g in keep_g for o in range(group_q * dh)]
            kv_t = torch.tensor(kv_idx, dtype=torch.long, device=device)
            q_t = torch.tensor(q_idx, dtype=torch.long, device=device)

            dst_l.self_attn.q_proj.weight.copy_(
                src_l.self_attn.q_proj.weight[q_t][:, keep_d_dev].to(torch.bfloat16).cpu()
            )
            dst_l.self_attn.k_proj.weight.copy_(
                src_l.self_attn.k_proj.weight[kv_t][:, keep_d_dev].to(torch.bfloat16).cpu()
            )
            dst_l.self_attn.v_proj.weight.copy_(
                src_l.self_attn.v_proj.weight[kv_t][:, keep_d_dev].to(torch.bfloat16).cpu()
            )
            dst_l.self_attn.o_proj.weight.copy_(
                src_l.self_attn.o_proj.weight[keep_d_dev][:, q_t].to(torch.bfloat16).cpu()
            )
            dst_l.self_attn.q_norm.weight.copy_(src_l.self_attn.q_norm.weight.to(torch.bfloat16).cpu())
            dst_l.self_attn.k_norm.weight.copy_(src_l.self_attn.k_norm.weight.to(torch.bfloat16).cpu())

            # Top MLP intermediate channels
            keep_m = torch.topk(mlp_imp[old_i], k=intermediate_size).indices.sort().values.to(device)
            dst_l.mlp.gate_proj.weight.copy_(
                src_l.mlp.gate_proj.weight[keep_m][:, keep_d_dev].to(torch.bfloat16).cpu()
            )
            dst_l.mlp.up_proj.weight.copy_(
                src_l.mlp.up_proj.weight[keep_m][:, keep_d_dev].to(torch.bfloat16).cpu()
            )
            dst_l.mlp.down_proj.weight.copy_(
                src_l.mlp.down_proj.weight[keep_d_dev][:, keep_m].to(torch.bfloat16).cpu()
            )

    student.tie_weights()
    n_params = sum(p.numel() for p in student.parameters())
    print(f"[prune] Student parameter count: {n_params:,} ({n_params/1e9:.3f}B)", flush=True)

    os.makedirs(out_dir, exist_ok=True)
    student.save_pretrained(out_dir, safe_serialization=True)
    for fname in os.listdir(tok_dir):
        shutil.copyfile(os.path.join(tok_dir, fname), os.path.join(out_dir, fname))
    # The pruned model is GPL-3.0-or-later; its license carries Qwen's Apache-2.0 notice.
    shutil.copyfile(os.path.join(REPO_ROOT, "release", "MODEL_LICENSE.txt"), os.path.join(out_dir, "LICENSE"))

    meta = {
        "total_params": n_params,
        "vocab_size": vocab_size,
        "num_layers": num_layers,
        "kept_layers": keep_layers,
        "hidden_size": hidden_size,
        "intermediate_size": intermediate_size,
        "num_heads": num_heads,
        "num_kv_heads": num_kv_heads,
        "head_dim": dh,
    }
    with open(os.path.join(out_dir, "pruned_meta.json"), "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)

    del base, student
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return out_dir


# ---------------------------------------------------------------------------
# 4. Stage 1: Packed Document Teacher Logit KD + <|commit|> Boundary Training
# ---------------------------------------------------------------------------


def _make_commit_cut(text, segmenter, rng):
    """Truncate `text` right after a valid IME commit unit (a whole clause or a
    compound-safe lexicon word boundary) so <|commit|> learns valid word/clause
    completeness without ever appearing inside left context."""
    valid_ends = []
    for m in re.finditer(r"[\u3400-\u4dbf\u4e00-\u9fff]+", text):
        run = m.group()
        words = segmenter(run)
        safe = _safe_run_boundaries(words)
        pos = m.start()
        for k, w in enumerate(words, 1):
            pos += len(w)
            if k in safe and pos >= 4:
                # Give natural clause ends 2x sampling weight
                valid_ends.append(pos)
                if k == len(words):
                    valid_ends.append(pos)
    if not valid_ends:
        return None
    cut = rng.choice(valid_ends)
    return text[:cut]


def build_packed_kd_blocks(jsonl_path, tok_dir, repo_root=REPO_ROOT, seq_len=512, commit_prob=0.35, max_tokens=None, seed=42):
    """Pack documents into fixed-length blocks of `seq_len` tokens with per-doc
    IDs (`doc_ids`) so attention never crosses documents (and <|commit|> never
    enters any subsequent token's causal history)."""
    import numpy as np
    from engine.lexicon import Lexicon
    from engine.personal import PersonalModel
    from lm import Tokenizer

    with open(os.path.join(tok_dir, "vocab_map.json"), encoding="utf-8") as f:
        vmap = json.load(f)
    eos_id = vmap["eos_id"]
    commit_id = vmap["commit_id"]
    tok = Tokenizer(tok_dir)
    lex = Lexicon(PersonalModel(""))
    rng = random.Random(seed)

    blocks_ids = []
    blocks_docs = []
    chunks_ids = []
    chunks_docs = []
    cur_ids = []
    cur_docs = []
    doc_counter = 1
    total_toks = 0
    next_log_toks = 100_000_000

    with open(jsonl_path, encoding="utf-8") as f:
        all_lines = [line for line in f if line.strip()]
    if not all_lines:
        raise RuntimeError(f"Empty corpus file: {jsonl_path}")

    epoch = 0
    batch_sz = 4096
    while True:
        if epoch > 0:
            rng.shuffle(all_lines)
        for b_start in range(0, len(all_lines), batch_sz):
            if max_tokens and total_toks >= max_tokens:
                break
            prep_texts = []
            prep_tails = []
            for line in all_lines[b_start : b_start + batch_sz]:
                text = json.loads(line)["text"].strip()
                if not text:
                    continue
                is_commit = commit_prob > 0 and rng.random() < commit_prob and bool(CJK_RE.search(text))
                if is_commit:
                    cut_text = _make_commit_cut(text, lex.segment, rng)
                    if cut_text:
                        prep_texts.append(cut_text)
                        prep_tails.append(commit_id)
                        continue
                prep_texts.append(text)
                prep_tails.append(eos_id)

            if not prep_texts:
                continue
            encs = tok._tok.encode_batch(prep_texts, add_special_tokens=False)
            for enc, tail_id in zip(encs, prep_tails):
                if max_tokens and total_toks >= max_tokens:
                    break
                ids = [eos_id] + enc.ids + [tail_id]
                if len(ids) > seq_len:
                    ids = ([eos_id] + ids[-(seq_len - 1):]) if tail_id == commit_id else ids[:seq_len]
                if len(ids) < 4:
                    continue

                if len(cur_ids) + len(ids) > seq_len:
                    rem = seq_len - len(cur_ids)
                    if rem >= 16 and tail_id != commit_id:
                        cur_ids.extend(ids[:rem])
                        cur_docs.extend([doc_counter] * rem)
                        leftover = ([eos_id] + ids[rem:]) if (len(ids) - rem) >= 3 else []
                    else:
                        cur_ids.extend([eos_id] * rem)
                        cur_docs.extend([0] * rem)  # doc_id 0 = padding
                        leftover = ids
                    blocks_ids.append(cur_ids)
                    blocks_docs.append(cur_docs)
                    total_toks += seq_len - cur_docs.count(0)
                    cur_ids, cur_docs = [], []
                    doc_counter = 1
                    if len(blocks_ids) >= 32768:
                        chunks_ids.append(np.asarray(blocks_ids, dtype=np.int32))
                        chunks_docs.append(np.asarray(blocks_docs, dtype=np.uint16))
                        blocks_ids.clear()
                        blocks_docs.clear()
                    if total_toks >= next_log_toks:
                        print(f"  [pack] {total_toks/1e6:,.1f}M tokens packed...", flush=True)
                        next_log_toks += 100_000_000
                    if max_tokens and total_toks >= max_tokens:
                        break
                    if leftover:
                        cur_ids.extend(leftover)
                        cur_docs.extend([doc_counter] * len(leftover))
                        doc_counter += 1
                else:
                    cur_ids.extend(ids)
                    cur_docs.extend([doc_counter] * len(ids))
                    doc_counter += 1
        epoch += 1
        if not max_tokens or total_toks >= max_tokens or epoch >= 3:
            break

    if blocks_ids:
        chunks_ids.append(np.asarray(blocks_ids, dtype=np.int32))
        chunks_docs.append(np.asarray(blocks_docs, dtype=np.uint16))
    arr_ids = np.concatenate(chunks_ids, axis=0) if chunks_ids else np.empty((0, seq_len), dtype=np.int32)
    arr_docs = np.concatenate(chunks_docs, axis=0) if chunks_docs else np.empty((0, seq_len), dtype=np.uint16)
    return arr_ids, arr_docs


def _doc_mask_and_pos(doc_ids):
    """Given doc_ids [B, L] (0 = pad), return:
      - attn_mask [B, 1, L, L] float (0.0 allowed, -inf masked)
      - pos_ids   [B, L] long (0, 1, 2, ... reset at the start of every doc)
      - valid_tgt [B, L-1] bool (True where token t and t+1 belong to same non-pad doc)
    """
    import torch

    B, L = doc_ids.shape
    device = doc_ids.device
    idx = torch.arange(L, device=device)
    causal = idx[None, :, None] >= idx[None, None, :]  # [1, L, L]
    same_doc = (doc_ids[:, :, None] == doc_ids[:, None, :]) & (doc_ids[:, :, None] > 0)
    allow = causal & same_doc
    # Ensure padded rows attend to themselves so softmax never gets all -inf (NaN)
    diag = torch.eye(L, dtype=torch.bool, device=device)[None, :, :]
    allow = allow | diag
    neg_inf = torch.finfo(torch.bfloat16).min
    mask = torch.where(allow[:, None, :, :], torch.zeros(1, dtype=torch.bfloat16, device=device), neg_inf)

    # Vectorized per-document position_ids (resets to 0 whenever doc_id changes)
    is_start = torch.ones((B, L), dtype=torch.bool, device=device)
    is_start[:, 1:] = doc_ids[:, 1:] != doc_ids[:, :-1]
    base_pos = idx[None, :].expand(B, L)
    start_pos = torch.where(is_start, base_pos, torch.zeros_like(base_pos))
    last_start = torch.cummax(start_pos, dim=1).values
    pos_ids = base_pos - last_start

    valid_tgt = (doc_ids[:, :-1] == doc_ids[:, 1:]) & (doc_ids[:, 1:] > 0)
    return mask, pos_ids, valid_tgt


def train_stage1_kd(
    pruned_dir,
    teacher_id,
    train_jsonl,
    val_jsonl,
    out_dir,
    repo_root=REPO_ROOT,
    teacher_rev=None,
    max_tokens=300_000_000,
    seq_len=512,
    micro_batch_size=16,
    eff_batch_size=64,
    lr=3e-4,
    kd_alpha=0.25,
    kd_temp=2.0,
    commit_prob=0.35,
    eval_every=250,
    save_every=500,
    seed=42,
    device="cuda",
):
    """Stage 1: Token-aligned Teacher Logit KD + <|commit|> boundary learning
    with automatic Google Drive checkpoint resume."""
    done_flag = os.path.join(out_dir, "STAGE1_DONE.json")
    if os.path.exists(done_flag) and os.path.exists(os.path.join(out_dir, "model.safetensors")):
        print(f"[stage1] Already completed in {out_dir}", flush=True)
        return out_dir

    import numpy as np
    import torch
    import torch.nn.functional as F
    from transformers import AutoModelForCausalLM

    torch.manual_seed(seed)
    os.makedirs(out_dir, exist_ok=True)
    ckpt_dir = os.path.join(out_dir, "ckpt_latest")
    blocks_cache = os.path.join(out_dir, f"packed_s{seq_len}_t{max_tokens}.npz")

    if os.path.exists(blocks_cache):
        print(f"[stage1] Loading cached packed blocks from {blocks_cache}...", flush=True)
        npz = np.load(blocks_cache)
        tr_ids, tr_docs, va_ids, va_docs = npz["tr_ids"], npz["tr_docs"], npz["va_ids"], npz["va_docs"]
    else:
        print("[stage1] Packing training & validation sequences...", flush=True)
        tr_ids, tr_docs = build_packed_kd_blocks(
            train_jsonl, pruned_dir, repo_root, seq_len=seq_len, commit_prob=commit_prob, max_tokens=max_tokens, seed=seed
        )
        va_ids, va_docs = build_packed_kd_blocks(
            val_jsonl, pruned_dir, repo_root, seq_len=seq_len, commit_prob=0.0, max_tokens=1_500_000, seed=seed + 1
        )
        np.savez(blocks_cache, tr_ids=tr_ids, tr_docs=tr_docs, va_ids=va_ids, va_docs=va_docs)
    print(f"[stage1] Train blocks: {len(tr_ids):,} (~{len(tr_ids)*seq_len/1e6:.1f}M toks) | Val blocks: {len(va_ids):,}", flush=True)

    with open(os.path.join(pruned_dir, "vocab_map.json"), encoding="utf-8") as f:
        vmap = json.load(f)
    commit_id = vmap["commit_id"]
    eos_id = vmap["eos_id"]
    kept_orig_ids = torch.tensor(vmap["kept_orig_ids"], dtype=torch.long, device=device)  # [32767]
    # Safe lookup table for teacher input_ids: maps commit_id (32767) -> orig_eos_id
    student_to_teacher = torch.cat([kept_orig_ids, kept_orig_ids[-1:]], dim=0)  # [32768]

    load_from = ckpt_dir if os.path.exists(os.path.join(ckpt_dir, "model.safetensors")) else pruned_dir
    print(f"[stage1] Loading student from {load_from}...", flush=True)
    student = _load_causal_lm(load_from, torch.bfloat16).to(device)

    print(f"[stage1] Loading teacher {teacher_id} (pre-slicing lm_head to 32,767 kept tokens)...", flush=True)
    t_kwargs = {}
    if teacher_rev:
        t_kwargs["revision"] = teacher_rev
    teacher_full = _load_causal_lm(teacher_id, torch.bfloat16, **t_kwargs).to(device)
    teacher_full.eval()
    teacher_full.requires_grad_(False)
    teacher_backbone = teacher_full.model
    teacher_head_w = teacher_full.lm_head.weight[kept_orig_ids].detach().clone()  # [32767, D_t]
    del teacher_full.lm_head
    torch.cuda.empty_cache()

    grad_accum = max(1, eff_batch_size // micro_batch_size)
    total_micro = len(tr_ids) // micro_batch_size
    total_steps = max(1, total_micro // grad_accum)
    warmup_steps = max(10, int(0.04 * total_steps))

    optimizer = torch.optim.AdamW(student.parameters(), lr=lr, betas=(0.9, 0.95), weight_decay=0.05)

    def get_lr(step):
        if step < warmup_steps:
            return lr * (step + 1) / warmup_steps
        prog = min(1.0, (step - warmup_steps) / max(1, total_steps - warmup_steps))
        return lr * (0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * prog)))

    start_step = 0
    perm = torch.randperm(len(tr_ids), generator=torch.Generator().manual_seed(seed))
    state_path = os.path.join(ckpt_dir, "train_state.pt")
    if os.path.exists(state_path):
        st = torch.load(state_path, map_location="cpu")
        optimizer.load_state_dict(st["optimizer"])
        start_step = int(st["step"])
        perm = st["perm"]
        print(f"[stage1] Resumed from step {start_step}/{total_steps}", flush=True)

    @torch.no_grad()
    def evaluate_val():
        student.eval()
        tot_nll, tot_toks = 0.0, 0
        for s in range(0, len(va_ids) * micro_batch_size // micro_batch_size, micro_batch_size):
            b_ids = torch.tensor(va_ids[s : s + micro_batch_size], dtype=torch.long, device=device)
            b_docs = torch.tensor(va_docs[s : s + micro_batch_size], dtype=torch.long, device=device)
            if len(b_ids) == 0:
                break
            mask, pos, valid = _doc_mask_and_pos(b_docs)
            logits = student(input_ids=b_ids, attention_mask=mask, position_ids=pos, use_cache=False).logits
            flat_v = valid.reshape(-1)
            if flat_v.any():
                shift_l = logits[:, :-1, :].reshape(-1, logits.size(-1))[flat_v].float()
                shift_y = b_ids[:, 1:].reshape(-1)[flat_v]
                tot_nll += F.cross_entropy(shift_l, shift_y, reduction="sum").item()
                tot_toks += int(flat_v.sum().item())
        student.train()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        avg_loss = tot_nll / max(1, tot_toks)
        return avg_loss, math.exp(min(20.0, avg_loss))

    val_loss0, val_ppl0 = evaluate_val()
    print(f"[stage1] Initial val_loss={val_loss0:.4f}, val_ppl={val_ppl0:.2f} | steps={total_steps}", flush=True)

    student.train()
    t0 = time.time()
    running_loss = 0.0

    for step in range(start_step, total_steps):
        cur_lr = get_lr(step)
        for pg in optimizer.param_groups:
            pg["lr"] = cur_lr
        optimizer.zero_grad(set_to_none=True)
        step_loss = 0.0

        for micro in range(grad_accum):
            m_idx = step * grad_accum + micro
            batch_rows = perm[m_idx * micro_batch_size : (m_idx + 1) * micro_batch_size]
            b_ids = torch.tensor(tr_ids[batch_rows.numpy()], dtype=torch.long, device=device)
            b_docs = torch.tensor(tr_docs[batch_rows.numpy()], dtype=torch.long, device=device)
            mask, pos, valid = _doc_mask_and_pos(b_docs)

            s_logits = student(input_ids=b_ids, attention_mask=mask, position_ids=pos, use_cache=False).logits
            flat_v = valid.reshape(-1)
            s_valid = s_logits[:, :-1, :].reshape(-1, s_logits.size(-1))[flat_v]  # [N, 32768]
            y_valid = b_ids[:, 1:].reshape(-1)[flat_v]                           # [N]

            ce_loss = F.cross_entropy(s_valid.float(), y_valid)

            # Teacher KD on non-<|commit|> targets (chunked to keep float32 workspace <300 MB)
            non_commit = y_valid != commit_id
            kd_loss = torch.zeros((), device=device, dtype=torch.float32)
            if non_commit.any() and kd_alpha < 1.0:
                with torch.no_grad():
                    t_in = student_to_teacher[b_ids]
                    t_h = teacher_backbone(
                        input_ids=t_in, attention_mask=mask, position_ids=pos, use_cache=False
                    ).last_hidden_state
                    t_h_valid = t_h[:, :-1, :].reshape(-1, t_h.size(-1))[flat_v][non_commit]  # [N_kd, D_t]

                s_kd = s_valid[non_commit, : commit_id]  # [N_kd, 32767]
                n_kd = s_kd.size(0)
                kl_sum = torch.zeros((), device=device, dtype=torch.float32)
                chunk = 2048
                inv_T = 1.0 / kd_temp
                for c_start in range(0, n_kd, chunk):
                    c_end = min(n_kd, c_start + chunk)
                    with torch.no_grad():
                        t_logits_c = F.linear(t_h_valid[c_start:c_end], teacher_head_w).float() * inv_T
                        t_probs_c = F.softmax(t_logits_c, dim=-1)
                    s_logp_c = F.log_softmax(s_kd[c_start:c_end].float() * inv_T, dim=-1)
                    kl_sum = kl_sum + F.kl_div(s_logp_c, t_probs_c, reduction="batchmean") * (c_end - c_start)
                kd_loss = (kl_sum / max(1, n_kd)) * (kd_temp * kd_temp)

            loss = (kd_alpha * ce_loss + (1.0 - kd_alpha) * kd_loss) / grad_accum
            loss.backward()
            step_loss += loss.item()

        torch.nn.utils.clip_grad_norm_(student.parameters(), 1.0)
        optimizer.step()
        running_loss += step_loss

        if step == start_step and torch.cuda.is_available():
            torch.cuda.empty_cache()

        if (step + 1) % 25 == 0 or step == 0:
            done_steps = step - start_step + 1
            toks_per_sec = done_steps * (grad_accum * micro_batch_size) * seq_len / max(1e-3, time.time() - t0)
            avg_l = running_loss / min(25, done_steps) if (step + 1) % 25 == 0 else step_loss
            if (step + 1) % 25 == 0:
                running_loss = 0.0
            print(
                f"[stage1] step {step+1}/{total_steps} | loss={avg_l:.4f} | lr={cur_lr:.2e} | {toks_per_sec:,.0f} tok/s",
                flush=True,
            )

        if (step + 1) % eval_every == 0:
            vl, vp = evaluate_val()
            print(f"  --> [val] step {step+1}: val_loss={vl:.4f}, val_ppl={vp:.2f}", flush=True)

        if (step + 1) % save_every == 0:
            os.makedirs(ckpt_dir, exist_ok=True)
            student.save_pretrained(ckpt_dir, safe_serialization=True)
            torch.save({"step": step + 1, "optimizer": optimizer.state_dict(), "perm": perm}, state_path)
            print(f"  --> [ckpt] Saved resumable checkpoint at step {step+1} to {ckpt_dir}", flush=True)

    final_vl, final_vp = evaluate_val()
    student.save_pretrained(out_dir, safe_serialization=True)
    for fname in os.listdir(pruned_dir):
        src_f = os.path.join(pruned_dir, fname)
        dst_f = os.path.join(out_dir, fname)
        if os.path.isfile(src_f) and not fname.endswith(".safetensors") and fname != "config.json":
            shutil.copyfile(src_f, dst_f)

    summary = {
        "initial_val_ppl": round(val_ppl0, 4),
        "final_val_ppl": round(final_vp, 4),
        "steps": total_steps,
        "tokens_trained": len(tr_ids) * seq_len,
        "teacher": teacher_id,
    }
    with open(done_flag, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    print(f"[stage1] Complete! {summary}", flush=True)
    del teacher_backbone, teacher_head_w, student
    torch.cuda.empty_cache()
    return out_dir


# ---------------------------------------------------------------------------
# 5. Stage 2: Simulated Zhuyin Confusion Sets + Tree-Attention Rerank Training
# ---------------------------------------------------------------------------

_WORKER_STATE = {}


def _init_conf_worker(repo_root):
    import collision_stats as cs
    import engine as eg
    from engine import candidates as cand_mod
    from engine import ngram as ngram_mod
    from engine.lexicon import Lexicon, is_traditional
    from engine.personal import PersonalModel
    import typing_eval as te

    personal = PersonalModel("")
    lex = Lexicon(personal)
    parts = ngram_mod.load_parts(lex)
    fusion = ngram_mod.NgramFusion(parts, lex) if parts is not None else None
    fair_read = te.make_fair_reading(lex.readings, lex.occ)

    class _LiteEngine:
        def __init__(self):
            self.lexicon = lex
            self.personal = personal
            self.fusion = fusion
            self.joiner = None
            self.swaps = False
            self.english = {}
            self.english_dict = set()
            self.copied = eg.copied.CopiedWords(lex)

    _WORKER_STATE["eng"] = _LiteEngine()
    _WORKER_STATE["lex"] = lex
    _WORKER_STATE["fusion"] = fusion
    _WORKER_STATE["fair_read"] = fair_read
    _WORKER_STATE["is_trad"] = is_traditional
    _WORKER_STATE["cs"] = cs
    _WORKER_STATE["cand_cls"] = cand_mod.CandidateSearch
    _WORKER_STATE["styles"] = te.STYLES


def _conf_worker_chunk(args):
    texts, max_cands, seed = args
    rng = random.Random(seed)
    st = _WORKER_STATE
    eng, lex, fusion = st["eng"], st["lex"], st["fusion"]
    fair_read, is_trad, cs = st["fair_read"], st["is_trad"], st["cs"]
    CandidateSearch, STYLES = st["cand_cls"], st["styles"]
    style_Pool = ("butlast", "butlast", "full", "full", "first", "lastfull", "mixedT", "tones")

    out = []
    for text in texts:
        runs = [(m.start(), m.group()) for m in re.finditer(r"[\u3400-\u4dbf\u4e00-\u9fff]+", text) if len(m.group()) >= 2]
        if not runs:
            continue
        # Sample up to 2 spans per document
        picked_runs = rng.sample(runs, min(2, len(runs)))
        for run_start, run in picked_runs:
            words = lex.segment(run)
            if not words:
                continue
            safe = _safe_run_boundaries(words)
            # 50% whole clause (if 2-12 chars), else compound-safe word/phrase spans
            if 2 <= len(run) <= 12 and rng.random() < 0.55:
                w_idx, target_words = 0, words
            else:
                want_long = rng.random() < 0.25
                spans = []
                for i in range(len(words)):
                    if i not in safe:
                        continue
                    acc = []
                    ch_len = 0
                    for j in range(i, min(len(words), i + 7)):
                        acc.append(words[j])
                        ch_len += len(words[j])
                        if (j + 1) not in safe:
                            continue
                        if (7 <= ch_len <= 12) if want_long else (2 <= ch_len <= 6 and len(acc) <= 3):
                            spans.append((i, list(acc)))
                if not spans:
                    if 2 <= len(run) <= 12:
                        w_idx, target_words = 0, words
                    else:
                        continue
                else:
                    w_idx, target_words = rng.choice(spans)
            target = "".join(target_words)
            if not (is_trad(target) and all(map(cs.is_cjk, target))):
                continue
            reading = []
            ok = True
            for w in target_words:
                r = fair_read(w)
                if not r:
                    ok = False
                    break
                reading.extend(r)
            if not ok or len(reading) > 13:
                continue

            span_offset = run_start + sum(len(w) for w in words[:w_idx])
            left_ctx = "" if rng.random() < 0.12 else text[:span_offset][-200:]
            tail_raw = text[span_offset + len(target) : span_offset + len(target) + 10]
            right_ctx = ""
            if tail_raw and cs.is_cjk(tail_raw[0]) and rng.random() < 0.25:
                for ch in tail_raw[:6]:
                    if not cs.is_cjk(ch):
                        break
                    right_ctx += ch

            style = rng.choice(style_Pool)
            symbols = STYLES[style](reading)
            if not symbols or len(symbols) > 38:
                continue

            if fusion is not None:
                fusion.set_context(left_ctx)
            search = CandidateSearch(eng, symbols)
            cjk_zero = [w for w, cost in search.costs.items() if cost == 0 and cs.is_cjk(w[0])]
            if len(cjk_zero) < 2:
                continue
            if target not in cjk_zero:
                cjk_zero.append(target)
                search.costs[target] = 0

            right_ng_txt = fusion.right_text(right_ctx) if fusion is not None else ""
            keys_lps = fusion.keys_logps(cjk_zero, search.costs, symbols) if fusion is not None else {}

            scored_rivals = []
            for w in cjk_zero:
                ng = fusion.logp(w) if fusion is not None else 0.0
                rng_lp = fusion.right_logp(w, right_ng_txt) if (fusion is not None and right_ng_txt) else 0.0
                adj = 0.3 * ng + (0.6 * rng_lp if right_ng_txt else 0.0) + keys_lps.get(w, 0.0)
                prior_rank = ng + keys_lps.get(w, 0.0) + 0.15 * math.log(lex.occ.get(w, 0) or 0.5)
                if w != target:
                    scored_rivals.append((prior_rank, w, round(adj, 4)))
                else:
                    target_adj = round(adj, 4)

            if not scored_rivals:
                continue
            scored_rivals.sort(key=lambda x: x[0], reverse=True)
            chosen = [[target, target_adj]] + [[w, a] for _, w, a in scored_rivals[: max_cands - 1]]
            out.append(
                {
                    "ctx": left_ctx,
                    "after": right_ctx,
                    "target": target,
                    "style": style,
                    "cands": chosen,
                }
            )
    return out


def build_confusion_sets(
    train_jsonl,
    out_jsonl,
    repo_root=REPO_ROOT,
    num_cases=200_000,
    max_cands=16,
    workers=None,
    seed=42,
):
    """Generate realistic Zhuyin candidate confusion sets in parallel on CPU."""
    if os.path.exists(out_jsonl):
        n_existing = sum(1 for _ in open(out_jsonl, encoding="utf-8"))
        if n_existing >= int(num_cases * 0.9):
            print(f"[conf] Reusing {n_existing:,} cached confusion sets at {out_jsonl}", flush=True)
            return out_jsonl

    os.makedirs(os.path.dirname(os.path.abspath(out_jsonl)), exist_ok=True)
    workers = workers or max(1, min(10, (os.cpu_count() or 2) - 1))
    rng = random.Random(seed)

    raw_texts = []
    max_read = num_cases * 3
    with open(train_jsonl, encoding="utf-8") as f:
        for line in f:
            row = json.loads(line)
            if row.get("source") != "en":
                raw_texts.append(row["text"])
                if len(raw_texts) >= max_read:
                    break
    rng.shuffle(raw_texts)

    chunk_sz = 1000
    tasks = [
        (raw_texts[i : i + chunk_sz], max_cands, seed + i)
        for i in range(0, len(raw_texts), chunk_sz)
    ]

    print(f"[conf] Generating ~{num_cases:,} Zhuyin confusion sets across {workers} CPU workers...", flush=True)
    t0 = time.time()
    collected = 0
    ctx = multiprocessing.get_context("spawn")
    with open(out_jsonl + ".tmp", "w", encoding="utf-8") as out_f, ctx.Pool(
        processes=workers, initializer=_init_conf_worker, initargs=(repo_root,)
    ) as pool:
        for rows in pool.imap_unordered(_conf_worker_chunk, tasks):
            for r in rows:
                out_f.write(json.dumps(r, ensure_ascii=False) + "\n")
                collected += 1
                if collected >= num_cases:
                    break
            if collected % 25_000 < len(rows):
                print(f"  [conf] {collected:,}/{num_cases:,} cases ({collected/max(1e-3, time.time()-t0):,.0f} cases/s)", flush=True)
            if collected >= num_cases:
                break

    os.replace(out_jsonl + ".tmp", out_jsonl)
    print(f"[conf] Wrote {collected:,} confusion sets to {out_jsonl} in {time.time()-t0:.1f}s", flush=True)
    return out_jsonl


def _pack_confusion_tree(item, tok, eos_id, space_tok_ids, max_ctx_toks=160, max_nodes=96):
    """Build a single ContextLM-identical tree-attention instance for one
    confusion set (handling trailing-space healing, candidate trie prefixes,
    leaf nodes for <|commit|> / teacher boundary reads, and optional right_ctx)."""
    ctx = item["ctx"]
    after = item.get("after", "")
    can_heal = len(space_tok_ids) > 0
    if can_heal and ctx and ctx.endswith(" ") and len(ctx) >= 2 and _healable_prev(ctx[-2]):
        pending_space = True
        body = ctx[:-1]
    else:
        pending_space = False
        body = ctx or "\n"

    body_ids = tok.encode(body, add_special_tokens=False)[-max_ctx_toks:]
    ctx_ids = [eos_id] + body_ids
    C = len(ctx_ids)

    tail_ids = tok.encode(after, add_special_tokens=False)[:8] if after else []

    nodes = []
    node_id = {}
    cand_seqs = []
    valid_cands = []

    for w, adj in item["cands"]:
        s = tok.encode((" " + w) if pending_space else w, add_special_tokens=False)
        if not s:
            continue
        full_s = s + tail_ids
        # Check if adding all ancestors of full_s fits within max_nodes
        new_ancs = [tuple(full_s[:d]) for d in range(1, len(full_s) + 1) if tuple(full_s[:d]) not in node_id]
        if len(nodes) + len(new_ancs) > max_nodes:
            if not valid_cands:  # ensure target at index 0 always fits
                full_s = full_s[:max_nodes]
                s = s[: min(len(s), len(full_s))]
                new_ancs = [tuple(full_s[:d]) for d in range(1, len(full_s) + 1) if tuple(full_s[:d]) not in node_id]
            else:
                continue
        for anc in new_ancs:
            node_id[anc] = len(nodes)
            nodes.append(anc)
        cand_seqs.append((s, full_s))
        valid_cands.append((w, float(adj)))

    if len(valid_cands) < 2:
        return None

    M = len(nodes)
    L = C + M
    input_ids = ctx_ids + [p[-1] for p in nodes]
    pos_ids = list(range(C)) + [C + len(p) - 1 for p in nodes]

    # Boolean mask [L, L]
    import numpy as np

    allow = np.zeros((L, L), dtype=np.bool_)
    # Causal over context
    for i in range(C):
        allow[i, : i + 1] = True
    # Trie nodes attend to all context + their trie ancestors
    allow[C:, :C] = True
    for i, p in enumerate(nodes):
        for d in range(1, len(p) + 1):
            allow[C + i, C + node_id[p[:d]]] = True

    # Extraction indices per candidate:
    #   first_tok = s[0] (read from log_probs[C - 1])
    #   step_pairs = [(C + node_id[full_s[:d]], full_s[d]) for d in range(1, len(full_s))]
    #   leaf_pos = C + node_id[tuple(s)]  (where <|commit|> / boundary punct is predicted!)
    cand_meta = []
    for (s, full_s), (_, adj) in zip(cand_seqs, valid_cands):
        steps = [(C + node_id[tuple(full_s[:d])], full_s[d]) for d in range(1, len(full_s))]
        leaf_pos = C + node_id[tuple(s)]
        cand_meta.append((s[0], steps, leaf_pos, adj))

    return {
        "input_ids": input_ids,
        "pos_ids": pos_ids,
        "allow": allow,
        "ctx_last": C - 1,
        "pending_space": pending_space,
        "has_after": bool(tail_ids),
        "cands": cand_meta,
    }


def _score_packed_batch(
    logits_or_h,
    batch_packed,
    pad_L,
    commit_id,
    space_tok_t,
    boundary_tok_t,
    commit_weight,
    is_teacher=False,
    tok_id_map=None,
    lm_head_w=None,
):
    """Extract per-candidate scores [K_i] for each confusion set in a batch from
    one batched tree-attention forward pass. Only slices active rows
    [ctx_last : len(input_ids)], skipping unused context prefix & padding rows."""
    import torch
    import torch.nn.functional as F

    out_scores = []
    out_commit_lps = []

    for b_idx, pk in enumerate(batch_packed):
        offset = pk["ctx_last"]
        end_pos = len(pk["input_ids"])
        sub = logits_or_h[b_idx, offset:end_pos]
        if lm_head_w is not None:
            sub = F.linear(sub, lm_head_w)
        lp = F.log_softmax(sub.float(), dim=-1)  # [M + 1, V]
        lp_ctx = lp[0]
        space_logz = (
            torch.logsumexp(lp_ctx[space_tok_t], dim=0)
            if (pk["pending_space"] and len(space_tok_t) > 0)
            else 0.0
        )

        c_scores = []
        c_commits = []
        for first_tok, steps, leaf_pos, adj in pk["cands"]:
            ft = tok_id_map[first_tok] if tok_id_map is not None else first_tok
            sc = lp_ctx[ft] - space_logz
            for node_pos, target_tok in steps:
                tt = tok_id_map[target_tok] if tok_id_map is not None else target_tok
                sc = sc + lp[node_pos - offset, tt]
            if is_teacher:
                # Teacher has no <|commit|> token; use natural punctuation/EOS boundary plausibility
                # when no right_ctx follows, penalizing broken prefixes like '無可救' or '簽名的'.
                b_lp = (
                    torch.logsumexp(lp[leaf_pos - offset, boundary_tok_t], dim=0)
                    if not pk["has_after"]
                    else torch.zeros_like(sc)
                )
                sc = sc + (0.35 * b_lp) + adj
                c_commits.append(b_lp)
            else:
                cm_lp = lp[leaf_pos - offset, commit_id]
                sc = sc + commit_weight * cm_lp + adj
                c_commits.append(cm_lp)
            c_scores.append(sc)

        out_scores.append(torch.stack(c_scores))
        out_commit_lps.append(torch.stack(c_commits))
    return out_scores, out_commit_lps


def train_stage2_rerank(
    stage1_dir,
    teacher_id,
    confusion_jsonl,
    out_dir,
    teacher_rev=None,
    max_cases=200_000,
    val_cases=4000,
    batch_size=24,
    epochs=1,
    lr=5e-5,
    commit_weight=0.5,
    kd_weight=0.35,
    lm_anchor_weight=0.15,
    temp=1.0,
    teacher_temp=1.5,
    save_every=400,
    seed=42,
    device="cuda",
):
    """Stage 2: End-to-end Tree-Attention Listwise Rerank fine-tuning over real
    Zhuyin candidate confusion sets with Teacher soft-margin distillation."""
    done_flag = os.path.join(out_dir, "STAGE2_DONE.json")
    if os.path.exists(done_flag) and os.path.exists(os.path.join(out_dir, "model.safetensors")):
        print(f"[stage2] Already completed in {out_dir}", flush=True)
        return out_dir

    import numpy as np
    import torch
    import torch.nn.functional as F
    from transformers import AutoModelForCausalLM
    from lm import Tokenizer

    torch.manual_seed(seed)
    os.makedirs(out_dir, exist_ok=True)
    ckpt_dir = os.path.join(out_dir, "ckpt_latest")

    with open(os.path.join(stage1_dir, "vocab_map.json"), encoding="utf-8") as f:
        vmap = json.load(f)
    eos_id = vmap["eos_id"]
    commit_id = vmap["commit_id"]
    kept_orig_ids_list = vmap["kept_orig_ids"]
    kept_orig_ids = torch.tensor(kept_orig_ids_list, dtype=torch.long, device=device)
    student_to_teacher = torch.cat([kept_orig_ids, kept_orig_ids[-1:]], dim=0)

    tok = Tokenizer(stage1_dir)
    sp = tok.encode(" ", add_special_tokens=False)
    sp_piece = tok.convert_ids_to_tokens(sp[0]) if len(sp) == 1 else "Ġ"
    space_ids = sorted(
        tid for piece, tid in tok.get_vocab().items()
        if tid < commit_id and piece.startswith(sp_piece) and not piece.startswith(sp_piece * 2)
    )
    space_tok_s = torch.tensor(space_ids, dtype=torch.long, device=device)
    space_tok_t = kept_orig_ids[space_tok_s]

    boundary_pieces = ["，", "。", "！", "？", "、", "；", "：", " ", "\n"]
    b_ids_s = list({tok.encode(p, add_special_tokens=False)[0] for p in boundary_pieces} | {eos_id})
    boundary_tok_t = kept_orig_ids[torch.tensor(b_ids_s, dtype=torch.long, device=device)]

    print(f"[stage2] Packing up to {max_cases:,} confusion trees...", flush=True)
    packed_all = []
    with open(confusion_jsonl, encoding="utf-8") as f:
        for line in f:
            if len(packed_all) >= max_cases + val_cases:
                break
            pk = _pack_confusion_tree(json.loads(line), tok, eos_id, space_ids)
            if pk is not None:
                packed_all.append(pk)

    rng = random.Random(seed)
    rng.shuffle(packed_all)
    val_n = min(val_cases, max(500, len(packed_all) // 20))
    val_set = packed_all[:val_n]
    train_set = packed_all[val_n:]
    print(f"[stage2] Train confusion trees: {len(train_set):,} | Val: {len(val_set):,}", flush=True)

    load_from = ckpt_dir if os.path.exists(os.path.join(ckpt_dir, "model.safetensors")) else stage1_dir
    student = _load_causal_lm(load_from, torch.bfloat16).to(device)

    teacher = None
    if kd_weight > 0 and teacher_id:
        print(f"[stage2] Loading teacher {teacher_id} for confusion-set margin KD...", flush=True)
        t_kwargs = {}
        if teacher_rev:
            t_kwargs["revision"] = teacher_rev
        teacher = _load_causal_lm(teacher_id, torch.bfloat16, **t_kwargs).to(device)
        teacher.eval()
        teacher.requires_grad_(False)

    def collate_trees(batch):
        B = len(batch)
        pad_L = ((max(len(x["input_ids"]) for x in batch) + 15) // 16) * 16
        ids = torch.full((B, pad_L), eos_id, dtype=torch.long, device=device)
        pos = torch.zeros((B, pad_L), dtype=torch.long, device=device)
        allow = torch.eye(pad_L, dtype=torch.bool, device=device).unsqueeze(0).repeat(B, 1, 1)
        for i, x in enumerate(batch):
            n = len(x["input_ids"])
            ids[i, :n] = torch.tensor(x["input_ids"], dtype=torch.long, device=device)
            pos[i, :n] = torch.tensor(x["pos_ids"], dtype=torch.long, device=device)
            allow[i, :n, :n] = torch.from_numpy(x["allow"]).to(device)
        neg_inf = torch.finfo(torch.bfloat16).min
        mask = torch.where(allow[:, None, :, :], torch.zeros(1, dtype=torch.bfloat16, device=device), neg_inf)
        return ids, pos, mask, pad_L

    @torch.no_grad()
    def eval_rerank_acc(cw):
        student.eval()
        hits1, hits4, total = 0, 0, 0
        for s in range(0, len(val_set), batch_size):
            batch = val_set[s : s + batch_size]
            ids, pos, mask, pad_L = collate_trees(batch)
            logits = student(input_ids=ids, attention_mask=mask, position_ids=pos, use_cache=False).logits
            scores_list, _ = _score_packed_batch(
                logits, batch, pad_L, commit_id, space_tok_s, boundary_tok_t, cw, is_teacher=False
            )
            for sc in scores_list:
                # Target is always at index 0
                rank = int((sc[1:] >= sc[0]).sum().item())
                hits1 += int(rank == 0)
                hits4 += int(rank < 4)
                total += 1
        student.train()
        return hits1 / max(1, total), hits4 / max(1, total)

    base_top1_cw0, base_top4_cw0 = eval_rerank_acc(0.0)
    base_top1_cw, base_top4_cw = eval_rerank_acc(commit_weight)
    print(
        f"[stage2] Before Stage 2 val confusion-set accuracy:\n"
        f"   COMMIT_WEIGHT=0.0 : top-1={base_top1_cw0:.2%}, top-4={base_top4_cw0:.2%}\n"
        f"   COMMIT_WEIGHT={commit_weight}: top-1={base_top1_cw:.2%}, top-4={base_top4_cw:.2%}",
        flush=True,
    )

    steps_per_epoch = max(1, len(train_set) // batch_size)
    total_steps = steps_per_epoch * epochs
    warmup = max(10, int(0.05 * total_steps))
    optimizer = torch.optim.AdamW(student.parameters(), lr=lr, betas=(0.9, 0.95), weight_decay=0.02)

    start_step = 0
    state_path = os.path.join(ckpt_dir, "stage2_state.pt")
    if os.path.exists(state_path):
        st = torch.load(state_path, map_location="cpu")
        optimizer.load_state_dict(st["optimizer"])
        start_step = int(st["step"])
        print(f"[stage2] Resumed from step {start_step}/{total_steps}", flush=True)

    student.train()
    t0 = time.time()
    for step in range(start_step, total_steps):
        ep = step // steps_per_epoch
        in_ep = step % steps_per_epoch
        if in_ep == 0 and step > start_step:
            random.Random(seed + ep).shuffle(train_set)

        prog = min(1.0, max(0.0, (step - warmup) / max(1, total_steps - warmup)))
        cur_lr = (lr * (step + 1) / warmup) if step < warmup else (lr * (0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * prog))))
        for pg in optimizer.param_groups:
            pg["lr"] = cur_lr

        batch = train_set[in_ep * batch_size : (in_ep + 1) * batch_size]
        ids, pos, mask, pad_L = collate_trees(batch)

        optimizer.zero_grad(set_to_none=True)
        s_logits = student(input_ids=ids, attention_mask=mask, position_ids=pos, use_cache=False).logits
        s_scores, s_commits = _score_packed_batch(
            s_logits, batch, pad_L, commit_id, space_tok_s, boundary_tok_t, commit_weight, is_teacher=False
        )

        # 1) Listwise InfoNCE loss (target = index 0) + <|commit|> positive/negative margin
        rank_losses = []
        commit_losses = []
        for sc, cm in zip(s_scores, s_commits):
            rank_losses.append(-F.log_softmax(sc / temp, dim=0)[0])
            # Encourage target's <|commit|> log-prob to exceed average rival <|commit|> by a margin
            commit_losses.append(F.relu(0.5 - (cm[0] - cm[1:].mean())))
        loss_rank = torch.stack(rank_losses).mean() + 0.15 * torch.stack(commit_losses).mean()

        # 2) Teacher Confusion-Set Soft-Label KL
        loss_kd = torch.zeros((), device=device)
        if teacher is not None and kd_weight > 0:
            with torch.no_grad():
                t_ids = student_to_teacher[ids]
                t_h = teacher.model(input_ids=t_ids, attention_mask=mask, position_ids=pos, use_cache=False).last_hidden_state
                t_scores, _ = _score_packed_batch(
                    t_h,
                    batch,
                    pad_L,
                    0,
                    space_tok_t,
                    boundary_tok_t,
                    0.0,
                    is_teacher=True,
                    tok_id_map=kept_orig_ids_list,
                    lm_head_w=teacher.lm_head.weight,
                )
            kls = []
            for sc_s, sc_t in zip(s_scores, t_scores):
                p_t = F.softmax(sc_t.detach() / teacher_temp, dim=0)
                lp_s = F.log_softmax(sc_s / teacher_temp, dim=0)
                kls.append(F.kl_div(lp_s, p_t, reduction="sum") * (teacher_temp * teacher_temp))
            loss_kd = torch.stack(kls).mean()

        # 3) Context Causal LM Anchor (keeps token probabilities calibrated for LmJoiner & bounds)
        anchor_losses = []
        for i, pk in enumerate(batch):
            c_last = pk["ctx_last"]
            if c_last >= 2:
                anchor_losses.append(F.cross_entropy(s_logits[i, :c_last].float(), ids[i, 1 : c_last + 1]))
        loss_anchor = torch.stack(anchor_losses).mean() if anchor_losses else torch.zeros((), device=device)

        loss = (1.0 - kd_weight) * loss_rank + kd_weight * loss_kd + lm_anchor_weight * loss_anchor
        loss.backward()
        torch.nn.utils.clip_grad_norm_(student.parameters(), 1.0)
        optimizer.step()

        if (step + 1) % 50 == 0 or step == 0:
            rate = (step - start_step + 1) * batch_size / max(1e-3, time.time() - t0)
            print(
                f"[stage2] step {step+1}/{total_steps} | loss={loss.item():.4f} "
                f"(rank={loss_rank.item():.3f}, kd={loss_kd.item():.3f}, lm={loss_anchor.item():.3f}) | {rate:.1f} sets/s",
                flush=True,
            )

        if (step + 1) % 250 == 0:
            a1, a4 = eval_rerank_acc(commit_weight)
            a1_0, _ = eval_rerank_acc(0.0)
            print(
                f"  --> [val] step {step+1}: top-1={a1:.2%} (cw=0: {a1_0:.2%}), top-4={a4:.2%}",
                flush=True,
            )

        if (step + 1) % save_every == 0:
            os.makedirs(ckpt_dir, exist_ok=True)
            student.save_pretrained(ckpt_dir, safe_serialization=True)
            torch.save({"step": step + 1, "optimizer": optimizer.state_dict()}, state_path)

    fin_top1_cw0, fin_top4_cw0 = eval_rerank_acc(0.0)
    fin_top1_cw, fin_top4_cw = eval_rerank_acc(commit_weight)
    student.save_pretrained(out_dir, safe_serialization=True)
    for fname in os.listdir(stage1_dir):
        src_f = os.path.join(stage1_dir, fname)
        dst_f = os.path.join(out_dir, fname)
        if os.path.isfile(src_f) and not fname.endswith(".safetensors") and fname != "config.json" and fname != "STAGE1_DONE.json":
            shutil.copyfile(src_f, dst_f)

    summary = {
        "before_top1_cw0": round(base_top1_cw0, 4),
        "before_top1_cw": round(base_top1_cw, 4),
        "after_top1_cw0": round(fin_top1_cw0, 4),
        "after_top1_cw": round(fin_top1_cw, 4),
        "after_top4_cw": round(fin_top4_cw, 4),
        "commit_weight": commit_weight,
        "train_cases": len(train_set),
        "epochs": epochs,
    }
    with open(done_flag, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    print(f"[stage2] Complete! {json.dumps(summary, indent=2)}", flush=True)
    del student, teacher
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return out_dir


# ---------------------------------------------------------------------------
# 6. GGUF Export (f16, Q8_0 ~105 MB, Q4_K_M ~62 MB)
# ---------------------------------------------------------------------------


def export_gguf_variants(hf_dir, converter_path, out_dir, prefix="zhiyin-0.1b-reranker"):
    """Convert trained HF checkpoint to f16, Q8_0, and Q4_K_M GGUF files."""
    import ctypes
    import subprocess
    import llama_cpp as ll

    os.makedirs(out_dir, exist_ok=True)
    f16_path = os.path.join(out_dir, f"{prefix}-f16.gguf")
    q8_path = os.path.join(out_dir, f"{prefix}-q8_0.gguf")
    q4_path = os.path.join(out_dir, f"{prefix}-q4_k_m.gguf")

    if not os.path.exists(f16_path):
        conv_dir = os.path.dirname(os.path.abspath(converter_path))
        wrapper = (
            "import sys\n"
            f"sys.path.insert(0, {conv_dir!r})\n"
            "import conversion.base as cb\n"
            "_orig = cb.TextModel.get_vocab_base_pre\n"
            "def _patched(self, vocab):\n"
            "    try:\n"
            "        return _orig(self, vocab)\n"
            "    except NotImplementedError:\n"
            "        return 'qwen2'\n"
            "cb.TextModel.get_vocab_base_pre = _patched\n"
            "import convert_hf_to_gguf\n"
            f"sys.argv = ['convert_hf_to_gguf.py', {hf_dir!r}, '--outtype', 'f16', '--outfile', {f16_path!r}]\n"
            "convert_hf_to_gguf.main()\n"
        )
        cmd = [sys.executable, "-c", wrapper]
        print("$ convert_hf_to_gguf (qwen2 32k BPE) ->", f16_path, flush=True)
        subprocess.run(cmd, check=True)

    for dst, ftype, label in (
        (q8_path, ll.LLAMA_FTYPE_MOSTLY_Q8_0, "Q8_0"),
        (q4_path, ll.LLAMA_FTYPE_MOSTLY_Q4_K_M, "Q4_K_M"),
    ):
        if not os.path.exists(dst):
            params = ll.llama_model_quantize_default_params()
            params.ftype = ftype
            params.nthread = os.cpu_count() or 4
            rc = ll.llama_model_quantize(os.fsencode(f16_path), os.fsencode(dst), ctypes.byref(params))
            if rc != 0:
                raise RuntimeError(f"GGUF quantize {label} failed ({rc})")
        mb = os.path.getsize(dst) / (1024 * 1024)
        print(f"[gguf] {label:6s}: {dst} ({mb:.1f} MB)", flush=True)

    return {"f16": f16_path, "q8_0": q8_path, "q4_k_m": q4_path}


# ---------------------------------------------------------------------------
# 7. Standalone CLI Entrypoint (for Lab RTX 4090 / Linux CUDA Server)
# ---------------------------------------------------------------------------

PRESETS = {
    "fast_poc": dict(target_chars=160_000_000, stage1_tokens=80_000_000, stage2_cases=80_000, stage2_epochs=1),
    "standard": dict(target_chars=600_000_000, stage1_tokens=300_000_000, stage2_cases=220_000, stage2_epochs=1),
    "max_quality": dict(target_chars=1_500_000_000, stage1_tokens=800_000_000, stage2_cases=400_000, stage2_epochs=2),
}


def main():
    import argparse
    import tarfile

    ap = argparse.ArgumentParser(description="Train Zhiyin-0.1B Tree-Rerank model on a CUDA GPU (RTX 4090 / A100 / H100).")
    ap.add_argument("--preset", choices=list(PRESETS), default="standard", help="training scale preset (default: standard)")
    ap.add_argument("--work-dir", default=os.path.join(REPO_ROOT, "build", "reranker_01b_work"), help="directory for caches, checkpoints, and outputs")
    ap.add_argument("--run-name", default="zhiyin-0.1b-reranker-v1")
    ap.add_argument("--base-model", default="Qwen/Qwen3-0.6B-Base")
    ap.add_argument("--base-rev", default="da87bfb608c14b7cf20ba1ce41287e8de496c0cd")
    ap.add_argument("--teacher", default=None, help="Teacher model ID (default: Qwen/Qwen3-4B-Base on >=70GB, Qwen/Qwen3-1.7B-Base on 24-40GB; pass Qwen/Qwen3-4B-Base explicitly on 24GB 4090 if desired)")
    ap.add_argument("--commit-weight", type=float, default=0.5)
    ap.add_argument("--gguf-converter", default=None, help="optional path to llama.cpp convert_hf_to_gguf.py")
    ap.add_argument("--collect-only", action="store_true", help="only collect & clean the multi-domain Taiwan corpus (CPU only, no CUDA needed)")
    ap.add_argument("--target-chars", type=int, default=None, help="override target corpus characters (default: from --preset)")
    ap.add_argument("--stage1-tokens", type=int, default=None, help="override Stage 1 KD training tokens (default: from --preset)")
    ap.add_argument("--stage2-cases", type=int, default=None, help="override Stage 2 confusion set count (default: from --preset)")
    ap.add_argument("--stage2-epochs", type=int, default=None, help="override Stage 2 training epochs (default: from --preset)")
    ap.add_argument("--micro-bs", type=int, default=None, help="override Stage 1 micro-batch size (for shared-server VRAM caps)")
    ap.add_argument("--eff-bs", type=int, default=None, help="override Stage 1 effective batch size")
    ap.add_argument("--stage2-bs", type=int, default=None, help="override Stage 2 batch size")
    ap.add_argument("--save-every", type=int, default=250, help="Stage 1 checkpoint interval in steps (default: 250)")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    cfg = dict(PRESETS[args.preset])
    if args.target_chars is not None:
        cfg["target_chars"] = args.target_chars
    if args.stage1_tokens is not None:
        cfg["stage1_tokens"] = args.stage1_tokens
    if args.stage2_cases is not None:
        cfg["stage2_cases"] = args.stage2_cases
    if args.stage2_epochs is not None:
        cfg["stage2_epochs"] = args.stage2_epochs

    if args.collect_only:
        out_corpus = os.path.abspath(args.work_dir)
        prepare_corpora(
            cache_dir=out_corpus,
            repo_root=REPO_ROOT,
            target_chars=cfg["target_chars"],
            seed=args.seed,
        )
        return

    import torch
    from huggingface_hub import snapshot_download

    assert torch.cuda.is_available(), "CUDA GPU not found! Run on an NVIDIA GPU (RTX 4090 / A100 / H100)."
    gpu_name = torch.cuda.get_device_name(0)
    vram_gb = torch.cuda.get_device_properties(0).total_memory / 1e9

    if vram_gb >= 70:
        default_teacher, micro_bs, stage2_bs = "Qwen/Qwen3-4B-Base", 32, 32
    elif vram_gb >= 35:
        default_teacher, micro_bs, stage2_bs = "Qwen/Qwen3-1.7B-Base", 16, 20
    else:  # 24 GB (RTX 4090 / RTX 3090 / L4)
        default_teacher = "Qwen/Qwen3-1.7B-Base"
        is_4b = args.teacher and "4B" in args.teacher
        micro_bs = 12 if is_4b else 16
        stage2_bs = 12 if is_4b else 20

    teacher_id = args.teacher or default_teacher
    eff_bs = args.eff_bs or 64
    if args.micro_bs is not None:
        micro_bs = args.micro_bs
    if args.stage2_bs is not None:
        stage2_bs = args.stage2_bs

    work_dir = os.path.abspath(args.work_dir)
    corpus_dir = os.path.join(work_dir, "corpus_cache", args.preset)
    run_dir = os.path.join(work_dir, args.run_name)
    os.makedirs(corpus_dir, exist_ok=True)
    os.makedirs(run_dir, exist_ok=True)

    print(f"=== Zhiyin-0.1B Training ({args.preset}) ===")
    print(f"GPU     : {gpu_name} ({vram_gb:.1f} GB) | CPUs: {os.cpu_count()}")
    print(f"Teacher : {teacher_id} | Stage1 micro_bs={micro_bs} (eff={eff_bs}) | Stage2 bs={stage2_bs}")
    print(f"WorkDir : {work_dir}", flush=True)

    train_j, val_j, _ = prepare_corpora(
        cache_dir=corpus_dir,
        repo_root=REPO_ROOT,
        target_chars=cfg["target_chars"],
        seed=args.seed,
    )

    base_snap = snapshot_download(args.base_model, revision=args.base_rev)
    tok_dir = os.path.join(run_dir, "stage0_tok32k")
    pruned_dir = os.path.join(run_dir, "stage0_pruned_01b")

    build_closed_sub_bpe(
        base_model_dir=base_snap,
        train_jsonl=train_j,
        out_dir=tok_dir,
        repo_root=REPO_ROOT,
        vocab_size=32768,
        gguf_converter_path=args.gguf_converter,
    )
    prune_qwen3_to_01b(
        base_model_dir=base_snap,
        tok_dir=tok_dir,
        train_jsonl=train_j,
        out_dir=pruned_dir,
        device="cuda",
    )

    stage1_dir = os.path.join(run_dir, "stage1_kd")
    train_stage1_kd(
        pruned_dir=pruned_dir,
        teacher_id=teacher_id,
        train_jsonl=train_j,
        val_jsonl=val_j,
        out_dir=stage1_dir,
        repo_root=REPO_ROOT,
        max_tokens=cfg["stage1_tokens"],
        seq_len=512,
        micro_batch_size=micro_bs,
        eff_batch_size=eff_bs,
        commit_prob=0.35,
        save_every=args.save_every,
        seed=args.seed,
        device="cuda",
    )

    conf_jsonl = os.path.join(corpus_dir, f"confusions_{cfg['stage2_cases']}.jsonl")
    build_confusion_sets(
        train_jsonl=train_j,
        out_jsonl=conf_jsonl,
        repo_root=REPO_ROOT,
        num_cases=cfg["stage2_cases"],
        max_cands=16,
        seed=args.seed,
    )

    stage2_dir = os.path.join(run_dir, "stage2_reranker_final")
    train_stage2_rerank(
        stage1_dir=stage1_dir,
        teacher_id=teacher_id,
        confusion_jsonl=conf_jsonl,
        out_dir=stage2_dir,
        max_cases=cfg["stage2_cases"],
        batch_size=stage2_bs,
        epochs=cfg["stage2_epochs"],
        commit_weight=args.commit_weight,
        seed=args.seed,
        device="cuda",
    )

    export_tar = os.path.join(run_dir, f"{args.run_name}-hf.tar.gz")
    with tarfile.open(export_tar, "w:gz") as tar:
        tar.add(stage2_dir, arcname=f"{args.run_name}/hf")
    print(f"=== ALL DONE! Exported HF checkpoint: {export_tar} ({os.path.getsize(export_tar)/1e6:.1f} MB) ===", flush=True)


if __name__ == "__main__":
    main()

