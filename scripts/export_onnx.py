"""
Export the trained model to quantised ONNX for free-tier hosting.

    python scripts/export_onnx.py                 # export ./model
    python scripts/export_onnx.py --src checkpoints/checkpoint-500

Why this exists
---------------
The blocker for free hosting is PyTorch, not the model. Torch costs ~250 MB of
RAM before a single weight is loaded, which puts the app over every free 512 MB
tier. ONNX Runtime does the same job in ~60 MB, and int8 quantisation cuts the
weights from ~308 MB to ~77 MB.

    torch + fp32 weights : ~1.3 GB  -> needs a paid instance
    onnxruntime + int8   : ~250 MB  -> fits a free instance, and runs faster

Export runs here (torch available); serving needs only onnxruntime, so the
deployed image never installs torch at all.
"""
from __future__ import annotations

import argparse
import os
import shutil
import sys
import time

os.environ.setdefault("TRANSFORMERS_NO_TF", "1")
os.environ.setdefault("USE_TF", "0")
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, HERE)

DEFAULT_SRC = os.path.join(HERE, "model")
DEFAULT_OUT = os.path.join(HERE, "model_onnx")


def dir_size_mb(path: str) -> float:
    total = 0
    for root, _dirs, files in os.walk(path):
        for f in files:
            try:
                total += os.path.getsize(os.path.join(root, f))
            except OSError:
                pass
    return total / (1024 * 1024)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", default=DEFAULT_SRC,
                    help="trained model directory (or a checkpoint)")
    ap.add_argument("--out", default=DEFAULT_OUT)
    ap.add_argument("--no-quantize", action="store_true",
                    help="export fp32 ONNX only, skip int8")
    args = ap.parse_args()

    if not os.path.isfile(os.path.join(args.src, "config.json")):
        print("no model at %s" % args.src)
        print("train first, or pass --src checkpoints/checkpoint-<n>")
        return

    try:
        from optimum.onnxruntime import ORTModelForSeq2SeqLM
        from transformers import AutoTokenizer
    except ImportError as exc:
        print("missing export tooling: %s" % exc)
        print("install with:  pip install optimum[onnxruntime]")
        return

    started = time.time()
    fp32_dir = args.out + "_fp32"
    shutil.rmtree(fp32_dir, ignore_errors=True)

    print("exporting %s -> ONNX ..." % args.src)
    model = ORTModelForSeq2SeqLM.from_pretrained(args.src, export=True)
    model.save_pretrained(fp32_dir)
    AutoTokenizer.from_pretrained(args.src).save_pretrained(fp32_dir)
    print("  fp32 ONNX: %.1f MB" % dir_size_mb(fp32_dir))

    if args.no_quantize:
        shutil.rmtree(args.out, ignore_errors=True)
        os.rename(fp32_dir, args.out)
        print("\ndone in %.1fs -> %s" % (time.time() - started, args.out))
        return

    # int8 dynamic quantisation: weights to int8, activations computed in
    # float at runtime. No calibration data needed, and for structured text
    # generation the quality cost is small relative to a 4x size cut.
    from onnxruntime.quantization import QuantType, quantize_dynamic

    shutil.rmtree(args.out, ignore_errors=True)
    os.makedirs(args.out, exist_ok=True)

    quantised = 0
    for name in sorted(os.listdir(fp32_dir)):
        src = os.path.join(fp32_dir, name)
        dst = os.path.join(args.out, name)
        if name.endswith(".onnx"):
            print("  quantising %s ..." % name)
            quantize_dynamic(src, dst, weight_type=QuantType.QInt8)
            quantised += 1
        elif os.path.isfile(src):
            shutil.copy2(src, dst)          # tokenizer + config files

    if not quantised:
        print("no .onnx graphs found - export may have failed")
        return

    before, after = dir_size_mb(fp32_dir), dir_size_mb(args.out)
    print("\nquantised %d graph(s)" % quantised)
    print("  fp32 : %6.1f MB" % before)
    print("  int8 : %6.1f MB   (%.1fx smaller)" % (after, before / max(after, 0.1)))
    print("\ndone in %.1fs -> %s" % (time.time() - started, args.out))
    print("serving this needs onnxruntime only - no torch.")

    shutil.rmtree(fp32_dir, ignore_errors=True)


if __name__ == "__main__":
    main()
