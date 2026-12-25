"""Quantize the LM's f16 GGUF file to Q8_0 for the llama.cpp backend.

Make the f16 file first with llama.cpp's converter (its repository, or the
copy vendored in llama-cpp-python's source; it needs torch, transformers and
gguf), from the mtmattqq/Zhiyin-1-Motif-0.1B snapshot:

    python convert_hf_to_gguf.py SNAPSHOT_DIR --outtype f16 \
        --outfile data/models/zhiyin-1-motif-0.1b-f16.gguf

Usage: .venv/bin/python tools/quantize_gguf.py [SRC] [DST]
(default: data/models/zhiyin-1-motif-0.1b-f16.gguf -> engine.GGUF_MODEL)
"""

import ctypes
import os
import sys

import llama_cpp as ll

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODELS = os.path.join(HERE, "data", "models")


def main():
    src = sys.argv[1] if len(sys.argv) > 1 else os.path.join(MODELS, "zhiyin-1-motif-0.1b-f16.gguf")
    dst = sys.argv[2] if len(sys.argv) > 2 else os.path.join(MODELS, "zhiyin-1-motif-0.1b-q8_0.gguf")
    params = ll.llama_model_quantize_default_params()
    params.ftype = ll.LLAMA_FTYPE_MOSTLY_Q8_0
    params.nthread = os.cpu_count() or 4
    rc = ll.llama_model_quantize(os.fsencode(src), os.fsencode(dst), ctypes.byref(params))
    if rc != 0:
        sys.exit(f"quantizing failed ({rc})")
    print(f"wrote {dst}")


if __name__ == "__main__":
    main()
