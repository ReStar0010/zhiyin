#!/usr/bin/env python3
"""Average two fine-tuned checkpoints of the same model, weight by weight (WiSE-FT).

Zhiyin 1 Motif 0.1B as released in 知音 0.2.1 is the plain average of two
Stage 2 checkpoints of colab/reranker_01b.py: step 3,000 (0.2.0's model) and
step 74,000 (the end of training), chosen on the seed=1 development set:

    .venv/bin/python tools/merge_checkpoints.py STEP3000_HF STEP74000_HF OUT_DIR --alpha 0.5

Each weight becomes alpha * FIRST + (1 - alpha) * SECOND, computed in float32
and stored in the checkpoints' own dtype (bfloat16). Both checkpoints must
have the same tensors, shapes and dtypes, and the same config and tokenizer
files. OUT_DIR gets those files, the model's license (release/MODEL_LICENSE.txt)
and the merged weights: the bf16 checkpoint that tools/publish_hf.py uploads.
The 8-bit MLX weights 知音 ships are tools/quantize_mlx.py --device gpu of it;
the GGUF is llama.cpp's convert_hf_to_gguf.py of it, then tools/quantize_gguf.py.

Runs on the CPU with MLX; nothing uses the network.
"""

import argparse
import filecmp
import os
import shutil
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODEL_LICENSE = os.path.join(ROOT, "release", "MODEL_LICENSE.txt")
WEIGHTS = "model.safetensors"
# Must be byte-identical in both checkpoints: the merge only makes sense for
# two points of one fine-tuning run.
SHARED_FILES = (
    "config.json", "generation_config.json", "tokenizer.json", "tokenizer_config.json",
    "vocab.json", "merges.txt", "special_tokens_map.json", "vocab_map.json",
)
# Also copied, from whichever checkpoint has them (the pruning step's summary).
OPTIONAL_FILES = ("added_tokens.json", "pruned_meta.json")


def check_same_model(first, second):
    for name in SHARED_FILES:
        a, b = os.path.join(first, name), os.path.join(second, name)
        if os.path.exists(a) != os.path.exists(b):
            sys.exit(f"{name} is in only one of the checkpoints")
        if os.path.exists(a) and not filecmp.cmp(a, b, shallow=False):
            sys.exit(f"{name} differs between the checkpoints: not the same model")


def average_weights(first, second, alpha):
    """{tensor name: alpha * first + (1 - alpha) * second}, as mlx arrays."""
    import mlx.core as mx

    a = mx.load(os.path.join(first, WEIGHTS))
    b = mx.load(os.path.join(second, WEIGHTS))
    if a.keys() != b.keys():
        sys.exit(f"the checkpoints have different tensors: {sorted(a.keys() ^ b.keys())[:5]}")
    merged = {}
    for name, wa in a.items():
        wb = b[name]
        if wa.shape != wb.shape or wa.dtype != wb.dtype:
            sys.exit(f"{name} differs between the checkpoints: {wa.shape} {wa.dtype} vs {wb.shape} {wb.dtype}")
        mixed = alpha * wa.astype(mx.float32) + (1 - alpha) * wb.astype(mx.float32)
        merged[name] = mixed.astype(wa.dtype)
    return merged


def save_checkpoint(out, merged, first, second):
    """Write the merged checkpoint to `out` whole or not at all."""
    import mlx.core as mx

    tmp = out + ".tmp"
    shutil.rmtree(tmp, ignore_errors=True)
    os.makedirs(tmp)
    # transformers refuses a safetensors file whose metadata lacks format=pt.
    mx.save_safetensors(os.path.join(tmp, WEIGHTS), merged, metadata={"format": "pt"})
    for name in SHARED_FILES + OPTIONAL_FILES:
        for checkpoint in (first, second):
            src = os.path.join(checkpoint, name)
            if os.path.exists(src):
                shutil.copyfile(src, os.path.join(tmp, name))
                break
    # The checkpoints' own LICENSE may predate the model's license; never copy it.
    shutil.copyfile(MODEL_LICENSE, os.path.join(tmp, "LICENSE"))
    os.replace(tmp, out)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("first", help="Hugging Face checkpoint folder")
    ap.add_argument("second", help="Hugging Face checkpoint folder of the same model")
    ap.add_argument("out", help="folder to write (must not exist)")
    ap.add_argument("--alpha", type=float, default=0.5, help="weight of FIRST (default 0.5)")
    args = ap.parse_args()
    out = os.path.normpath(args.out)  # a trailing slash would put out + ".tmp" inside out
    if not 0.0 <= args.alpha <= 1.0:
        sys.exit("--alpha must be between 0 and 1")
    if os.path.exists(out):
        sys.exit(f"{out} exists")
    if not os.path.isfile(MODEL_LICENSE):
        sys.exit(f"{MODEL_LICENSE} missing: the merged model must ship with its license")

    import mlx.core as mx

    mx.set_default_device(mx.cpu)
    check_same_model(args.first, args.second)
    merged = average_weights(args.first, args.second, args.alpha)
    save_checkpoint(out, merged, args.first, args.second)
    print(f"wrote {out}: {len(merged)} tensors, {args.alpha} x {args.first} + {1 - args.alpha} x {args.second}")


if __name__ == "__main__":
    main()
