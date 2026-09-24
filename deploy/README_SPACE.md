---
title: PromptForge
emoji: 🔮
colorFrom: purple
colorTo: pink
sdk: docker
app_port: 7860
pinned: false
---

# PromptForge

Turns a rough request into a detailed, engineered prompt so any AI gives you
the full answer instead of a shallow one.

Type what you want to know, and the app writes the prompt for you to paste
into ChatGPT, Claude, Gemini or Perplexity.

## How it works

Two generators sit behind one API:

- **Engine** - a rule-based prompt architect. Instant, always available.
- **Model** - a fine-tuned seq2seq model, used once it passes the quality gate.

The app starts on the engine and upgrades itself when a trained model is
published, so it is never out of service while a model is being trained.

Set `PROMPTFORGE_MODEL_REPO` to a Hub model repo to enable the trained model.
