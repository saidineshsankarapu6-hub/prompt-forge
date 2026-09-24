# PromptForge

You know the AI has the information. You just can't get it out — you ask a short
question, you get a short, shallow answer.

PromptForge fixes the input side. Type roughly what you want, and it writes a
fully engineered prompt: expert role, an explicit coverage checklist the AI has
to work through, depth rules, output format, and a self-check at the end. Copy
it into ChatGPT, Claude, Gemini, Perplexity — any model — and you get the
complete answer instead of the summary.

```
you type:     how to start a dropshipping business in india

you get:      Act as a hands-on practitioner who has done starting a dropshipping
              business in india many times and knows where people get stuck.

              The task: how to start a dropshipping business in india.

              Treat me as a complete beginner - build from zero and do not
              assume background.

              Cover every one of these, each as its own section:
              1. Prerequisites: tools, accounts, skills, realistic cost and
                 realistic time needed
              2. The complete ordered steps, with nothing skipped and no
                 hand-waving
              ... (9 more)

              Use concrete specifics throughout - real names, real numbers,
              versions, dates and worked examples...
```

---

## Quick start

```bash
pip install -r requirements.txt
python serve.py
```

Open <http://127.0.0.1:8000>. It works immediately — no API key, no account,
nothing sent to any third party. Everything runs on your machine.

---

## Two generators

The app ships with two ways to produce a prompt. You pick in the UI.

| | Engine | Trained model |
|---|---|---|
| Speed (your CPU) | **~5 ms** | ~20 s |
| Quality | Excellent | Reproduces the engine |
| Needs training | No | Yes |
| What it is | Rule-based prompt architect | `flan-t5` fine-tuned on the engine's output |

**Default is the engine, and for everyday use you should leave it there.**

That deserves a straight explanation, because the model was the harder half of
this build. The model is trained by distillation: the engine writes ~12,000
gold prompts, and the network learns to reproduce them. That teaches it the
*structure* of a good prompt and makes it robust to messy phrasing — but it
cannot invent domain knowledge that was never in its training targets. So its
ceiling is the engine's quality, reached ~4000x more slowly.

The model is worth having for three real reasons:

- it is **yours** — your weights, offline, no dependency on anyone's API
- it generalises to phrasings and topic blends no rule anticipated
- it is the right starting point if you later train on *better* targets
  (see [Making the model actually better](#making-the-model-actually-better))

---

## Training your own model

### Option A — Google Colab (recommended, ~20 minutes, free)

Open `notebooks/train_on_colab.ipynb` in
[Colab](https://colab.research.google.com/), set Runtime → T4 GPU, and run the
cells. It builds a 30k-row dataset, fine-tunes `flan-t5-base`, evaluates, and
hands you a `model.zip`. Unzip it into the project as `model/`.

### Option B — locally on CPU

Measured on the target machine (Ryzen 5 3500U, 4 cores, 6 GB RAM):

```
0.351 samples/sec  ->  full 12k dataset x 3 epochs = 28.5 hours
```

That is not practical, so the local recipe trains on a subset:

```bash
python data/build_dataset.py --n 12000
python train.py --limit 2000 --epochs 2 --max-target 400 --threads 4 --freeze-encoder
```

Roughly 2–3 hours, and you get a working model. For a genuinely good one, use
Colab.

Useful flags:

| Flag | Why |
|---|---|
| `--freeze-encoder` | Trains the decoder only. ~35% faster; the encoder only reads a short, highly regular control string. |
| `--threads 4` | Measured faster than 8 — SMT hurt throughput here. |
| `--limit N` | Cap training rows. |
| `--bench 8` | Run 8 steps, print throughput and a full-run ETA, exit. |
| `--smoke` | 20 steps end to end, to prove the pipeline works. |

### Check it

```bash
python evaluate.py --n 60
```

Evaluates on **held-out topics** — `data/build_dataset.py` splits topics, not
rows, so validation subjects never appear in training. Reported metrics:

- `instruction rate` — does the output address an AI rather than answer the user
- `answer leakage` — did it start answering instead of prompting (**want 0%**)
- `has role line` / `has numbered list` / `avg items` — structural fidelity
- `token F1 vs teacher` — overlap with the engine's prompt for the same spec
- `fallback to engine` — how often output was rejected as degenerate

---

## How it works

```
your text
    |
    v
PromptSpec            promptforge/spec.py
  intent detection, normalisation, control-string serialisation
    |
    +---------------------------+
    |                           |
    v                           v
teacher engine            trained model        promptforge/engine.py
  ~5ms, rule-based          ~20s, flan-t5      promptforge/model.py
    |                           |
    +------------+--------------+
                 v
        degenerate-output check -- falls back to engine
                 v
            FastAPI            promptforge/api.py
                 v
             web UI            web/
```

### The pieces

| File | Role |
|---|---|
| `promptforge/spec.py` | Request schema + weighted-regex intent detection across 11 goal types |
| `promptforge/engine.py` | The teacher. Writes gold prompts; heavily randomised so the model learns a mapping, not a template |
| `promptforge/layout.py` | Newline-safe encoding (see below) |
| `promptforge/model.py` | Model loading, generation, degenerate-output detection, fallback |
| `promptforge/api.py` | FastAPI routes |
| `data/topics.py` | ~355 topics across 11 domains, request phrasings, audience/constraint banks |
| `data/build_dataset.py` | Synthesises the corpus with topic-disjoint splits |
| `train.py` | Fine-tuning, CPU and GPU |
| `evaluate.py` | Held-out structural evaluation |

### Two things worth knowing

**T5 cannot represent newlines.** Its SentencePiece vocabulary has no `\n`
token, so `"a:\n1. x"` round-trips to `"a: 1. x"`. Trained naively, the model
could never learn list or paragraph layout and every prompt would arrive as one
unreadable block. `promptforge/layout.py` swaps newlines for a real added token
(`<nl>`) before tokenizing and back after decoding. Both training and inference
import from that one module, because if the two sides disagreed about the
marker, users would see literal `<nl>` strings in their prompts.

**Overlong targets are dropped, not truncated.** A target cut mid-sentence
teaches the model to stop abruptly. Synthetic data is free, so rows longer than
`--max-target` are discarded instead.

---

## API

```bash
curl -X POST http://127.0.0.1:8000/api/generate \
  -H "Content-Type: application/json" \
  -d '{"request": "explain transformers", "level": "beginner", "depth": "comprehensive"}'
```

| Route | Purpose |
|---|---|
| `POST /api/generate` | Generate a prompt |
| `GET /api/detect?q=` | Intent detection only |
| `GET /api/options` | Valid values for every control |
| `GET /api/health` | Status + whether a trained model is loaded |

`POST /api/generate` fields: `request` (required), `intent`, `level`, `depth`,
`fmt`, `tone`, `audience`, `include`, `avoid`, `flags`, `engine`
(`"engine"` | `"model"`), `variants`.

`flags` controls the behavioural clauses: `examples`, `sources`, `selfcheck`,
`clarify`, `notruncate`.

---

## Making the model actually better

The model's ceiling is its training targets. To raise it, raise them — the
pipeline does not change:

1. **Better targets.** Replace the synthetic corpus with prompt/response pairs
   from a strong model, or hand-written expert prompts. `train.py` only needs
   `{"input": ..., "target": ...}` JSONL.
2. **Topic-specific coverage.** The engine's checklists are per-intent. Making
   them per-*domain* (a dropshipping checklist that names GST registration and
   COD margins) gives the model real knowledge to learn.
3. **A bigger base.** `--model google/flan-t5-base` on Colab; `flan-t5-large`
   if you have the VRAM.

---

## Notes

- No network calls at runtime. No telemetry.
- `model/`, `checkpoints/` and the generated `*.jsonl` are gitignored.
- The UI badge shows which generator produced each prompt, so you can compare
  them directly.
