"""
Inference wrapper around the fine-tuned model.

Loads ./model if it exists and generates prompts from it. Falls back to the
teacher engine when no trained model is present, or when the model returns
something degenerate - so the API always returns a usable prompt.
"""
from __future__ import annotations

import os
import re
import threading

os.environ.setdefault("TRANSFORMERS_NO_TF", "1")
os.environ.setdefault("USE_TF", "0")
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

from .engine import build_prompt  # noqa: E402
from .layout import decode_layout  # noqa: E402
from .spec import PromptSpec  # noqa: E402

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DEFAULT_MODEL_DIR = os.path.join(HERE, "model")
DEFAULT_ONNX_DIR = os.path.join(HERE, "model_onnx")


class PromptModel:
    """Thread-safe lazy-loading wrapper. Falls back to the engine on any failure."""

    def __init__(self, model_dir: str = DEFAULT_MODEL_DIR, threads: int = 0):
        self.model_dir = model_dir
        self.threads = threads
        self._tok = None
        self._model = None
        self._lock = threading.Lock()
        self._load_error: "str | None" = None

        # Preferred backend when an ONNX export exists: same weights, but no
        # torch, ~4x smaller and faster on CPU - which is what lets the app run
        # on a free host. Torch stays as the local/dev fallback.
        self._onnx = None
        onnx_dir = os.environ.get("PROMPTFORGE_ONNX_DIR", DEFAULT_ONNX_DIR)
        try:
            from .onnx_runner import OnnxPromptModel

            candidate = OnnxPromptModel(onnx_dir, threads=threads)
            if candidate.available:
                self._onnx = candidate
        except ImportError:
            self._onnx = None

    # -- loading ------------------------------------------------------
    @property
    def available(self) -> bool:
        if self._onnx is not None and self._onnx.available:
            return True
        return os.path.isfile(os.path.join(self.model_dir, "config.json"))

    def fetch_from_hub(self) -> bool:
        """
        Pull the current production model from the Hugging Face Hub.

        The deployed app has no access to the machine doing the training, so
        weights travel through the Hub: promote_model.py uploads a checkpoint
        once it passes the quality gate, and the server downloads it here.
        Returns False (never raises) so a registry problem degrades the app to
        the built-in engine instead of taking it down.
        """
        repo = os.environ.get("PROMPTFORGE_MODEL_REPO", "").strip()
        if not repo:
            return False
        try:
            from huggingface_hub import snapshot_download

            path = snapshot_download(repo_id=repo, local_dir=self.model_dir)
            self._load_error = None
            print("[promptforge] model pulled from %s -> %s" % (repo, path))
            return True
        except Exception as exc:
            self._load_error = "hub fetch failed: %s" % exc
            print("[promptforge] %s (falling back to engine)" % self._load_error)
            return False

    def load(self) -> bool:
        """Load the model once. Returns True if a trained model is usable."""
        if self._model is not None:
            return True
        if not self.available:
            self._load_error = "no trained model at " + self.model_dir
            return False

        with self._lock:
            if self._model is not None:
                return True
            try:
                import torch
                from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

                if self.threads:
                    torch.set_num_threads(self.threads)
                self._tok = AutoTokenizer.from_pretrained(self.model_dir)
                model = AutoModelForSeq2SeqLM.from_pretrained(self.model_dir)
                model.eval()
                self._model = model
                self._load_error = None
                return True
            except Exception as exc:  # pragma: no cover - environment dependent
                self._load_error = "%s: %s" % (type(exc).__name__, exc)
                return False

    # -- generation ---------------------------------------------------
    def generate(
        self,
        spec: PromptSpec,
        max_new_tokens: int = 384,
        num_beams: int = 1,
        temperature: float = 0.0,
    ) -> "tuple[str, str]":
        """Return (prompt_text, source) where source is 'model' or 'engine'."""
        # ONNX path first when present - no torch, far less memory.
        if self._onnx is not None and self._onnx.available:
            try:
                text = decode_layout(
                    self._onnx.generate(spec.to_control_string(),
                                        max_new_tokens=max_new_tokens))
                if not _is_degenerate(text, spec):
                    return text, "model"
                return build_prompt(spec), "engine"
            except Exception:
                pass          # fall through to torch, then to the engine

        if not self.load():
            return build_prompt(spec), "engine"

        try:
            import torch

            enc = self._tok(
                spec.to_control_string(),
                return_tensors="pt",
                truncation=True,
                max_length=192,
            )
            gen_kwargs = dict(
                max_new_tokens=max_new_tokens,
                num_beams=num_beams,
                no_repeat_ngram_size=0,
                early_stopping=num_beams > 1,
            )
            if temperature and temperature > 0:
                gen_kwargs.update(do_sample=True, temperature=temperature, top_p=0.92)

            with torch.no_grad():
                out = self._model.generate(**enc, **gen_kwargs)
            text = self._tok.decode(out[0], skip_special_tokens=True)
            text = decode_layout(text)

            if _is_degenerate(text, spec):
                return build_prompt(spec), "engine"
            return text, "model"
        except Exception:
            return build_prompt(spec), "engine"

    def info(self) -> dict:
        return {
            "backend": "onnx" if (self._onnx and self._onnx.available) else "torch",
            "onnx": self._onnx.info() if self._onnx else None,
            "model_dir": self.model_dir,
            "available": self.available,
            "loaded": self._model is not None,
            "error": self._load_error,
        }


# ----------------------------------------------------------------------
# Output hygiene
# ----------------------------------------------------------------------

_MIN_WORDS = 40


def _is_degenerate(text: str, spec: PromptSpec) -> bool:
    """Catch the failure modes of an undertrained seq2seq model."""
    words = text.split()
    if len(words) < _MIN_WORDS:
        return True

    # Runaway repetition: the same token dominating the output.
    if words:
        most = max(words.count(w) for w in set(words[:120]))
        if most > len(words) * 0.25:
            return True

    # The same sentence emitted over and over.
    sents = [s.strip() for s in re.split(r"(?<=[.!?])\s+", text) if s.strip()]
    if len(sents) > 4 and len(set(sents)) < len(sents) * 0.5:
        return True

    # The model must emit a prompt, never an answer to the question. If it
    # starts answering, the second-person framing disappears.
    lowered = text.lower()
    if not any(k in lowered for k in ("act as", "you are", "your ", "you ", "i want",
                                      "i need", "my ", "cover", "provide")):
        return True
    return False


_singleton: "PromptModel | None" = None


def get_model(model_dir: str = DEFAULT_MODEL_DIR, threads: int = 0) -> PromptModel:
    global _singleton
    if _singleton is None:
        _singleton = PromptModel(model_dir, threads)
    return _singleton
