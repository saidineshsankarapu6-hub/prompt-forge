"""
Fine-tune the PromptForge model.

    python train.py                     # full run, CPU defaults
    python train.py --smoke             # 30 steps, verifies the pipeline
    python train.py --model google/flan-t5-base --epochs 2

Defaults are tuned for a 4-core CPU with ~6 GB RAM: small batches with
gradient accumulation to keep the effective batch reasonable while the
resident set stays low.

Output goes to ./model, which serve.py loads directly.
"""
from __future__ import annotations

import argparse
import json
import os
import time

# Must precede the transformers import. Without this, transformers imports
# TensorFlow/Keras when they are present, which costs ~1 GB of RAM and pushes
# a 6 GB machine into swap - it showed up as 83s steps decaying to 55s.
os.environ.setdefault("TRANSFORMERS_NO_TF", "1")
os.environ.setdefault("USE_TF", "0")
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

import torch
from datasets import Dataset
from transformers import (
    AutoModelForSeq2SeqLM,
    AutoTokenizer,
    DataCollatorForSeq2Seq,
    Seq2SeqTrainer,
    Seq2SeqTrainingArguments,
)

from promptforge.layout import NL_TOKEN, encode_layout  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, "data")


def load_jsonl(path: str) -> list:
    with open(path, encoding="utf-8") as fh:
        return [json.loads(line) for line in fh if line.strip()]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="google/flan-t5-small",
                    help="base checkpoint to fine-tune")
    ap.add_argument("--out", default=os.path.join(HERE, "model"))
    ap.add_argument("--epochs", type=float, default=3.0)
    ap.add_argument("--batch", type=int, default=4)
    ap.add_argument("--accum", type=int, default=4,
                    help="gradient accumulation steps (effective batch = batch*accum)")
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--max-source", type=int, default=192)
    ap.add_argument("--max-target", type=int, default=352)
    ap.add_argument("--limit", type=int, default=0,
                    help="cap training rows; 0 = use all")
    ap.add_argument("--freeze-encoder", action="store_true",
                    help="train the decoder only - roughly 35%% faster on CPU")
    ap.add_argument("--threads", type=int, default=0,
                    help="torch CPU threads; 0 = leave default")
    ap.add_argument("--smoke", action="store_true",
                    help="tiny run to verify the pipeline end to end")
    ap.add_argument("--bench", type=int, default=0,
                    help="run N steps and report throughput, then exit")
    ap.add_argument("--resume", action="store_true",
                    help="resume from the latest checkpoint if one exists")
    ap.add_argument("--save-steps", type=int, default=50,
                    help="checkpoint interval; low so an interruption costs little")
    ap.add_argument("--eval-rows", type=int, default=200,
                    help="val rows used for loss tracking (does not affect weights)")
    ap.add_argument("--eval-steps", type=int, default=500)
    args = ap.parse_args()

    if args.threads:
        torch.set_num_threads(args.threads)

    cuda = torch.cuda.is_available()
    if cuda:
        print("torch %s | device cuda (%s)"
              % (torch.__version__, torch.cuda.get_device_name(0)))
    else:
        print("torch %s | device cpu | threads %d"
              % (torch.__version__, torch.get_num_threads()))

    # -- data ---------------------------------------------------------
    train_rows = load_jsonl(os.path.join(DATA, "train.jsonl"))
    val_rows = load_jsonl(os.path.join(DATA, "val.jsonl"))
    if args.limit:
        train_rows = train_rows[:args.limit]
    if args.smoke or args.bench:
        train_rows, val_rows = train_rows[:256], val_rows[:16]
    elif args.eval_rows and len(val_rows) > args.eval_rows:
        # Loss on a held-out sample is just a checkpoint-selection signal, so a
        # subset is statistically fine - and a full 1000-row CPU eval costs
        # ~30 min every time it runs. Training data is untouched.
        val_rows = val_rows[:args.eval_rows]
    print("data: %d train / %d val" % (len(train_rows), len(val_rows)))

    tok = AutoTokenizer.from_pretrained(args.model)
    # T5 cannot represent newlines; see promptforge/layout.py.
    added = tok.add_tokens([NL_TOKEN])
    print("layout token %r added=%d  vocab=%d" % (NL_TOKEN, added, len(tok)))

    def encode(batch):
        enc = tok(
            batch["input"],
            max_length=args.max_source,
            truncation=True,
            padding=False,
        )
        # Targets are NOT truncated here. A target cut mid-sentence teaches the
        # model to stop abruptly, so overlong rows are dropped below instead.
        labels = tok(
            text_target=[encode_layout(t) for t in batch["target"]],
            truncation=False,
            padding=False,
        )
        enc["labels"] = labels["input_ids"]
        return enc

    keep = ["input", "target"]
    train_ds = Dataset.from_list([{k: r[k] for k in keep} for r in train_rows])
    val_ds = Dataset.from_list([{k: r[k] for k in keep} for r in val_rows])
    train_ds = train_ds.map(encode, batched=True, remove_columns=keep,
                            desc="tokenizing train")
    val_ds = val_ds.map(encode, batched=True, remove_columns=keep,
                        desc="tokenizing val")

    # Drop rows whose target exceeds the cap rather than truncating them.
    before = len(train_ds)
    raw_lengths = [len(x) for x in train_ds["labels"]]
    print("target tokens: mean %.0f  max %d"
          % (sum(raw_lengths) / len(raw_lengths), max(raw_lengths)))
    train_ds = train_ds.filter(lambda ex: len(ex["labels"]) <= args.max_target,
                               desc="dropping overlong targets")
    val_ds = val_ds.filter(lambda ex: len(ex["labels"]) <= args.max_target)
    dropped = before - len(train_ds)
    print("dropped %d/%d rows over %d tokens (%.1f%%), %d remain"
          % (dropped, before, args.max_target, 100 * dropped / before, len(train_ds)))
    if not len(train_ds):
        raise SystemExit("every row exceeded --max-target; raise it")

    # Step cost is driven by the padded *target* length, so batches are grouped
    # by target length rather than the Trainer default of source length. This
    # is the single largest CPU speedup available here.
    train_ds = train_ds.add_column("length", [len(x) for x in train_ds["labels"]])

    # -- model --------------------------------------------------------
    model = AutoModelForSeq2SeqLM.from_pretrained(args.model)
    if len(tok) > model.config.vocab_size:
        model.resize_token_embeddings(len(tok))
    params = sum(p.numel() for p in model.parameters())
    print("model: %s  (%.1fM params)" % (args.model, params / 1e6))

    if args.freeze_encoder:
        # The encoder only has to read a short, highly regular control string;
        # nearly all the task-specific work happens in the decoder.
        for p in model.get_encoder().parameters():
            p.requires_grad = False
        trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
        print("encoder frozen: %.1fM of %.1fM params trainable"
              % (trainable / 1e6, params / 1e6))

    collator = DataCollatorForSeq2Seq(tok, model=model, padding="longest",
                                      label_pad_token_id=-100,
                                      pad_to_multiple_of=8)

    max_steps = -1
    if args.bench:
        max_steps = args.bench
    elif args.smoke:
        max_steps = 20

    # Transformers requires save_steps to be a multiple of eval_steps whenever
    # best-checkpoint restore is on. Frequent saves matter more here than best-
    # checkpoint selection - a 42-hour CPU run has to survive interruption - so
    # when the two conflict, keep the tight save cadence and drop the restore.
    load_best = not (args.smoke or args.bench)
    if load_best and args.save_steps % args.eval_steps != 0:
        print("save_steps=%d is not a multiple of eval_steps=%d -> keeping the "
              "frequent saves and disabling load_best_model_at_end; the final "
              "checkpoint is used." % (args.save_steps, args.eval_steps))
        load_best = False

    targs = Seq2SeqTrainingArguments(
        output_dir=os.path.join(HERE, "checkpoints"),
        overwrite_output_dir=not args.resume,
        num_train_epochs=1 if (args.smoke or args.bench) else args.epochs,
        max_steps=max_steps,
        group_by_length=True,
        length_column_name="length",
        per_device_train_batch_size=args.batch,
        per_device_eval_batch_size=args.batch,
        gradient_accumulation_steps=args.accum,
        learning_rate=args.lr,
        lr_scheduler_type="linear",
        warmup_ratio=0.03,
        weight_decay=0.01,
        logging_steps=25,
        eval_strategy="no" if (args.smoke or args.bench) else "steps",
        eval_steps=args.eval_steps,
        save_strategy="no" if args.bench else "steps",
        save_steps=args.save_steps,
        save_total_limit=2,
        load_best_model_at_end=load_best,
        metric_for_best_model="eval_loss",
        greater_is_better=False,
        predict_with_generate=False,   # generation during eval is slow on CPU
        report_to=[],
        dataloader_num_workers=2 if cuda else 0,  # workers cost more than they save on CPU
        use_cpu=not cuda,
        bf16=cuda and torch.cuda.is_bf16_supported(),
        fp16=cuda and not torch.cuda.is_bf16_supported(),
        seed=42,
    )

    trainer = Seq2SeqTrainer(
        model=model,
        args=targs,
        train_dataset=train_ds,
        eval_dataset=val_ds,
        data_collator=collator,
    )

    # Resume automatically when asked and a checkpoint is actually there, so the
    # same command works for a first launch and for every restart after it.
    ckpt_dir = os.path.join(HERE, "checkpoints")
    resume = None
    if args.resume and os.path.isdir(ckpt_dir):
        found = [d for d in os.listdir(ckpt_dir) if d.startswith("checkpoint-")]
        if found:
            latest = max(found, key=lambda d: int(d.split("-")[1]))
            resume = os.path.join(ckpt_dir, latest)
            print("resuming from %s" % latest)
    if args.resume and resume is None:
        print("no checkpoint found - starting from scratch")

    # Trainer restores save_steps from the checkpoint's trainer_state.json and
    # silently ignores the command-line value, so a resumed run keeps whatever
    # cadence the *original* run used. That matters here: this project is
    # resumed in short sessions, and an unexpectedly wide save gap means more
    # redone work after every shutdown. Rewrite the stored value to match.
    if resume:
        state_path = os.path.join(resume, "trainer_state.json")
        try:
            with open(state_path, encoding="utf-8") as fh:
                state = json.load(fh)
            if state.get("save_steps") != args.save_steps:
                print("checkpoint stored save_steps=%s -> rewriting to %d"
                      % (state.get("save_steps"), args.save_steps))
                state["save_steps"] = args.save_steps
                with open(state_path, "w", encoding="utf-8") as fh:
                    json.dump(state, fh, indent=2)
        except (OSError, ValueError) as exc:
            print("could not adjust save_steps in checkpoint (%s) - "
                  "continuing with the stored cadence" % exc)

    started = time.time()
    result = trainer.train(resume_from_checkpoint=resume)
    mins = (time.time() - started) / 60

    if args.bench:
        per_sample = result.metrics["train_runtime"] / max(1, result.metrics.get(
            "train_samples_per_second", 1) * result.metrics["train_runtime"])
        sps = result.metrics["train_samples_per_second"]
        rows = len(load_jsonl(os.path.join(DATA, "train.jsonl")))
        print("\n--- benchmark ---")
        print("throughput      : %.3f samples/sec" % sps)
        print("sec / opt step  : %.1f" % (args.batch * args.accum / max(sps, 1e-9)))
        for ep in (1, 2, 3):
            hours = rows * ep / max(sps, 1e-9) / 3600
            print("full %d epoch(s) over %d rows: %.1f hours" % (ep, rows, hours))
        return

    os.makedirs(args.out, exist_ok=True)
    trainer.save_model(args.out)
    tok.save_pretrained(args.out)
    with open(os.path.join(args.out, "train_info.json"), "w", encoding="utf-8") as fh:
        json.dump({
            "base_model": args.model,
            "params": params,
            "train_rows": len(train_rows),
            "epochs": args.epochs,
            "minutes": round(mins, 1),
            "max_source": args.max_source,
            "max_target": args.max_target,
        }, fh, indent=2)

    print("\ndone in %.1f min -> %s" % (mins, args.out))


if __name__ == "__main__":
    main()
