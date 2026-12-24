#!/usr/bin/env python3
"""Stage and publish Zhiyin 1 Motif 0.1B weights, tokenizer, license, and model card to Hugging Face.

Uploads to `mtmattqq/Zhiyin-1-Motif-0.1B` (or `--repo`) under GPL-3.0-or-later:
  - Root directory: unquantized bf16 Hugging Face checkpoint (`config.json`,
    `model.safetensors`, 32k tokenizer files, `generation_config.json`,
    `LICENSE`, `README.md`) so `transformers`, `mlx_lm`, and `tools/quantize_mlx.py`
    load `mtmattqq/Zhiyin-1-Motif-0.1B` directly.
  - `mlx-8bit/`: the pre-quantized 8-bit MLX folder macOS 知音 ships.
  - `gguf/`: `zhiyin-1-motif-0.1b-q8_0.gguf`, which Linux and Windows 知音
    ship (llama.cpp).

After the upload it tags the new revision `--source-ref` (default v0.2.1), the
知音 release whose source the model card and LICENSE point to.

Usage:
  .venv/bin/python tools/publish_hf.py --bf16-dir DIR [--mlx-dir DIR] [--gguf FILE ...]
      [--repo ID] [--source-ref TAG] [--version-note TEXT] [--private]
      [--token-file FILE] [--stage-only DIR]
(without --token-file, the token comes from HF_TOKEN or the saved login)
"""

import argparse
import os
import shutil
import sys
import tempfile

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODEL_LICENSE = os.path.join(ROOT, "release", "MODEL_LICENSE.txt")
DEFAULT_MLX = os.path.join(ROOT, "data", "models", "zhiyin-1-motif-0.1b-mlx-8bit")
DEFAULT_GGUF = os.path.join(ROOT, "data", "models", "zhiyin-1-motif-0.1b-q8_0.gguf")

HF_FILES = (
    "config.json",
    "generation_config.json",
    "model.safetensors",
    "model.safetensors.index.json",
    "tokenizer.json",
    "tokenizer_config.json",
    "vocab.json",
    "merges.txt",
    "special_tokens_map.json",
    "added_tokens.json",
    # Needed to continue Stage 2 training from these weights (colab/reranker_01b.py).
    "vocab_map.json",
    "pruned_meta.json",
)
REQUIRED_BF16_FILES = ("config.json", "model.safetensors", "tokenizer.json", "tokenizer_config.json")


def build_model_card(repo_id: str, version_note: str, source_ref: str) -> str:
    source = f"https://github.com/mtmatt/zhiyin/blob/{source_ref}"
    return f"""---
license: gpl-3.0
language:
  - zh
  - en
library_name: transformers
pipeline_tag: text-generation
base_model:
  - Qwen/Qwen3-0.6B-Base
tags:
  - qwen3
  - zhuyin
  - bopomofo
  - traditional-chinese
  - taiwan
  - ime
  - reranker
  - mlx
  - gguf
---

# Zhiyin 1 Motif 0.1B

**Zhiyin 1 Motif 0.1B** (`103,044,864` parameters) is a specialized Traditional Chinese (Taiwan) language model trained for real-time Zhuyin (Bopomofo) input method candidate and whole-sentence reranking in **[知音 (Zhiyin)](https://github.com/mtmatt/zhiyin)**.

- **Model Family**: Zhiyin 1 (`Motif` — 0.1B on-device ultra-low-latency tier)
- **Architecture**: `Qwen3ForCausalLM` (`12` layers, `hidden_size=768`, `intermediate_size=1792`, `8` query heads, `4` KV heads, `head_dim=128`, tied word embeddings)
- **Vocabulary**: `32,768` tokens — pruned Traditional Chinese (Taiwan) + ASCII BPE subset of Qwen3, with `<|endoftext|>` at ID `32766` and word/clause completeness boundary token `<|commit|>` at ID `32767`
- **Release**: {version_note}
- **Model License**: **GNU General Public License v3.0 or later (`GPL-3.0-or-later`)** (see `LICENSE`). Note that the [知音 (Zhiyin)](https://github.com/mtmatt/zhiyin) input method source code itself is separately licensed under the MIT License.

## Repository Layout

- `/` (root): Unquantized `bfloat16` Hugging Face `safetensors` weights and 32k tokenizer (`transformers` and `mlx-lm` compatible; serves as the preferred form for modification under GPLv3).
- `mlx-8bit/`: Pre-quantized 8-bit MLX runtime weights (`group_size=64`) shipped in 知音 on macOS (Apple Silicon).
- `gguf/`: Pre-quantized `GGUF` runtime weights (`zhiyin-1-motif-0.1b-q8_0.gguf`) shipped in 知音 on Linux and Windows (`llama.cpp`).

## Training Overview

1. **Vocabulary & Structural Pruning**: Pruned from `Qwen/Qwen3-0.6B-Base` (151,936 -> 32,768 BPE tokens covering Traditional Chinese characters, Taiwanese colloquial phrases, inline technical English, and `<|commit|>`), reducing total parameters from ~596M to 103.0M.
2. **Stage 1 — Token-Aligned Knowledge Distillation**: Distilled from `Qwen/Qwen3-4B-Base` (projected onto the 32,768-token Traditional Chinese sub-vocabulary) across a 7-domain Taiwan Traditional Chinese + technical English corpus, filtered against Mainland and Cantonese phrasing.
3. **Stage 2 — Zhuyin Confusion-Set Listwise Reranking**: Fine-tuned on Zhuyin candidate confusion sets generated from real Taiwanese text (abbreviated `first` / `butlast`, toneless `full`, and toned `tones` multi-word clauses), with a listwise softmax (InfoNCE) loss that ranks the typed text first, a `<|commit|>` margin so that incomplete word prefixes do not outrank complete words, soft-label KL distillation from `Qwen/Qwen3-4B-Base` over the same candidates, and a causal-LM loss on the preceding text to keep token probabilities calibrated.
4. **Checkpoint Averaging**: The released weights are the element-wise average (WiSE-FT, `alpha = 0.5`) of the Stage 2 checkpoints at step 3,000 and step 74,000 (`tools/merge_checkpoints.py`). The average was chosen over either checkpoint on a development set (`seed=1`) and then tested once on a separate held-out set (`seed=0`).

## Evaluation

Whole-sentence Zhuyin input in 知音, 360 held-out sentences (6–28 characters; UD Chinese GSD, PTT, Taiwanese news and conversation), none sharing an 8-character run with the training text. Folded Top-1 (first candidate correct):

| Condition | Qwen3-0.6B-Base (4-bit) | Zhiyin 1 Motif 0.1B (8-bit) |
| --- | ---: | ---: |
| Toned input, no preceding text | 76.7% | 80.8% |
| Toned input, with preceding text | 83.3% | 86.1% |
| Toneless input, no preceding text | 50.0% | 57.5% |
| Toneless input, with preceding text | 63.9% | 68.9% |
| Commit latency p50 / p95 (toned, no preceding text; Apple silicon) | 244 / 613 ms | 94 / 226 ms |
| Peak engine RSS | 764 MB | 505 MB |

On UD Chinese GSD (Wikipedia) sentences typed with tones and no preceding text it is still behind the 0.6B model (70.0% vs 76.7%).

## License, Corresponding Source, and Attribution

- **Zhiyin 1 Motif 0.1B Model Weights & Pruned Tokenizer**: Copyright (C) 2026 `mtmatt`, licensed under the **GNU General Public License v3.0 or later (`GPL-3.0-or-later`)**.
- **Corresponding Source**:
  - Unquantized `bfloat16` weights: this repository at revision `{source_ref}` (`https://huggingface.co/{repo_id}/tree/{source_ref}`)
  - Complete pruning, corpus preparation, distillation, confusion-set mining, checkpoint averaging, and MLX/GGUF quantization scripts at 知音 `{source_ref}`: [`colab/reranker_01b.py`]({source}/colab/reranker_01b.py), [`tools/merge_checkpoints.py`]({source}/tools/merge_checkpoints.py), [`tools/quantize_mlx.py`]({source}/tools/quantize_mlx.py), [`tools/quantize_gguf.py`]({source}/tools/quantize_gguf.py)
- **Upstream Base & Teacher Attribution (Apache License 2.0)**:
  - Derived from Alibaba Cloud's [`Qwen/Qwen3-0.6B-Base`](https://huggingface.co/Qwen/Qwen3-0.6B-Base) and distilled from [`Qwen/Qwen3-4B-Base`](https://huggingface.co/Qwen/Qwen3-4B-Base), Copyright 2024 Alibaba Cloud, licensed under the Apache License, Version 2.0 (see `LICENSE` for the full text and the notice of modifications).
- **Training Corpora** (each under its own terms; see each dataset's card):
  - [`yuhuanstudio/PTT-pretrain-zhtw`](https://huggingface.co/datasets/yuhuanstudio/PTT-pretrain-zhtw), 95% training split (its publisher requests academic or personal, non-commercial use; each post's copyright stays with its author)
  - [`adi-gov-tw/Taiwan-Tongues-ASR-CE-dataset-zhtw-sample`](https://huggingface.co/datasets/adi-gov-tw/Taiwan-Tongues-ASR-CE-dataset-zhtw-sample), [`iddle/dcard_conversations`](https://huggingface.co/datasets/iddle/dcard_conversations), [`yentinglin/TaiwanChat`](https://huggingface.co/datasets/yentinglin/TaiwanChat)
  - [`zetavg/zh-tw-wikipedia`](https://huggingface.co/datasets/zetavg/zh-tw-wikipedia), [`erhwenkuo/wikinews-zhtw`](https://huggingface.co/datasets/erhwenkuo/wikinews-zhtw), and one shard of English [`wikimedia/wikipedia`](https://huggingface.co/datasets/wikimedia/wikipedia)
  - Taiwanese web prose: [`botp/yentinglin-zh_TW_c4`](https://huggingface.co/datasets/botp/yentinglin-zh_TW_c4), [`liswei/common-crawl-zhtw`](https://huggingface.co/datasets/liswei/common-crawl-zhtw)
"""


def stage_bundle(
    *,
    bf16_dir: str,
    stage_dir: str,
    repo_id: str,
    version_note: str,
    source_ref: str,
    mlx_dir: str | None,
    gguf_paths: list[str],
) -> None:
    """Copy the repository's files into `stage_dir`: the bf16 checkpoint at the
    root, `mlx-8bit/` and `gguf/` (skipped when `mlx_dir` is empty or
    `gguf_paths` is []), LICENSE and the model card."""
    missing = [name for name in REQUIRED_BF16_FILES if not os.path.isfile(os.path.join(bf16_dir, name))]
    if missing:
        sys.exit(f"bf16 directory {bf16_dir} is missing: {', '.join(missing)}")
    if mlx_dir and not os.path.isfile(os.path.join(mlx_dir, "model.safetensors")):
        sys.exit(f"--mlx-dir {mlx_dir} has no model.safetensors")
    for path in gguf_paths:
        if not os.path.isfile(path):
            sys.exit(f"--gguf {path} not found")

    os.makedirs(stage_dir, exist_ok=True)
    for name in HF_FILES:
        src = os.path.join(bf16_dir, name)
        if os.path.isfile(src):
            shutil.copy2(src, os.path.join(stage_dir, name))
    shutil.copy2(MODEL_LICENSE, os.path.join(stage_dir, "LICENSE"))
    with open(os.path.join(stage_dir, "README.md"), "w", encoding="utf-8") as f:
        f.write(build_model_card(repo_id, version_note, source_ref))

    if mlx_dir:
        dst_mlx = os.path.join(stage_dir, "mlx-8bit")
        os.makedirs(dst_mlx, exist_ok=True)
        for name in HF_FILES:
            src = os.path.join(mlx_dir, name)
            if os.path.isfile(src):
                shutil.copy2(src, os.path.join(dst_mlx, name))
        shutil.copy2(MODEL_LICENSE, os.path.join(dst_mlx, "LICENSE"))

    if gguf_paths:
        dst_gguf = os.path.join(stage_dir, "gguf")
        os.makedirs(dst_gguf, exist_ok=True)
        for path in gguf_paths:
            shutil.copy2(path, os.path.join(dst_gguf, os.path.basename(path)))
        shutil.copy2(MODEL_LICENSE, os.path.join(dst_gguf, "LICENSE"))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--bf16-dir", required=True, help="Unquantized bf16 Hugging Face checkpoint directory")
    ap.add_argument("--mlx-dir", default=DEFAULT_MLX, help=f"Pre-quantized MLX 8-bit directory (default: {DEFAULT_MLX})")
    ap.add_argument("--gguf", action="append", default=[],
                    help=f"GGUF file to include under gguf/ (repeatable; default: {DEFAULT_GGUF})")
    ap.add_argument("--repo", default="mtmattqq/Zhiyin-1-Motif-0.1B", help="Target Hugging Face model repo ID")
    ap.add_argument("--source-ref", default="v0.2.1",
                    help="知音 git tag the card links to, also given to the uploaded revision (default: v0.2.1)")
    ap.add_argument("--version-note", default="Zhiyin 1 Motif 0.1B (Zhiyin 0.2.1)", help="Release label in model card")
    ap.add_argument("--commit-message", default="Upload Zhiyin 1 Motif 0.1B (bf16, MLX 8-bit, GGUF Q8_0) under GPL-3.0-or-later")
    ap.add_argument("--private", action="store_true", help="Create repo as private if it does not exist")
    ap.add_argument("--token-file", help="File holding the Hugging Face write token")
    ap.add_argument("--stage-only", metavar="DIR", help="Only stage files into DIR without uploading")
    args = ap.parse_args()

    bundle = dict(
        bf16_dir=args.bf16_dir,
        repo_id=args.repo,
        version_note=args.version_note,
        source_ref=args.source_ref,
        mlx_dir=args.mlx_dir,
        gguf_paths=args.gguf or [DEFAULT_GGUF],
    )
    if args.stage_only:
        stage_bundle(stage_dir=args.stage_only, **bundle)
        print(f"Staged Hugging Face bundle in {args.stage_only}")
        return

    token = None  # HfApi then reads HF_TOKEN or the saved login
    if args.token_file:
        with open(args.token_file, encoding="utf-8") as f:
            token = f.read().strip()

    from huggingface_hub import HfApi

    api = HfApi(token=token)
    print(f"Authenticated with Hugging Face as: {api.whoami().get('name')}")
    if api.repo_exists(args.repo) and any(t.name == args.source_ref for t in api.list_repo_refs(args.repo).tags):
        # Checked before uploading: the tag must name the revision this run uploads.
        sys.exit(f"{args.repo} already has the tag {args.source_ref}; pass another --source-ref")

    with tempfile.TemporaryDirectory(prefix="zhiyin_hf_") as tmp:
        stage_bundle(stage_dir=tmp, **bundle)
        api.create_repo(repo_id=args.repo, repo_type="model", private=args.private, exist_ok=True)
        upload = api.upload_folder(
            repo_id=args.repo,
            repo_type="model",
            folder_path=tmp,
            commit_message=args.commit_message,
        )
    api.create_tag(args.repo, tag=args.source_ref, revision=upload.oid, repo_type="model")
    print(f"Published to https://huggingface.co/{args.repo} (revision {upload.oid}, tagged {args.source_ref})")


if __name__ == "__main__":
    main()
