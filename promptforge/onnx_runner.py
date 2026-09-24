"""
Torch-free inference on the quantised ONNX export.

Only numpy, onnxruntime and tokenizers are imported here. That is the whole
point: PyTorch costs ~250 MB of RAM before loading a single weight, which puts
the app over every free 512 MB host. This path runs the same model in ~250 MB
total, so the deployed image never installs torch.

Greedy decoding with a KV cache. Three graphs, as optimum exports them:

    encoder_model.onnx            text -> encoder hidden states
    decoder_model.onnx            first step, returns the initial cache
    decoder_with_past_model.onnx  every later step, one token at a time

Without the cache each step would re-attend over the whole prefix, making a
350-token prompt roughly quadratic - the difference between ~10s and ~60s a
prompt on a slow free-tier CPU.
"""
from __future__ import annotations

import json
import os
from typing import Optional

import numpy as np

# Values are overwritten from generation_config.json when present.
_DEFAULT_START = 0
_DEFAULT_EOS = 1


class OnnxPromptModel:
    """Loads a quantised ONNX export and generates prompts from it."""

    def __init__(self, model_dir: str, threads: int = 0):
        self.model_dir = model_dir
        self.threads = threads
        self._enc = None
        self._dec = None
        self._dec_past = None
        self._tok = None
        self.start_id = _DEFAULT_START
        self.eos_id = _DEFAULT_EOS
        self._load_error: Optional[str] = None

    # -- loading ------------------------------------------------------
    @property
    def available(self) -> bool:
        return os.path.isfile(os.path.join(self.model_dir, "encoder_model.onnx"))

    def load(self) -> bool:
        if self._enc is not None:
            return True
        if not self.available:
            self._load_error = "no ONNX export at " + self.model_dir
            return False
        try:
            import onnxruntime as ort
            from tokenizers import Tokenizer

            opts = ort.SessionOptions()
            opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
            if self.threads:
                opts.intra_op_num_threads = self.threads
            # Free tiers give one small container; spawning extra op threads
            # costs more in contention than it returns.
            opts.inter_op_num_threads = 1
            providers = ["CPUExecutionProvider"]

            def sess(name):
                return ort.InferenceSession(
                    os.path.join(self.model_dir, name), opts, providers=providers)

            self._enc = sess("encoder_model.onnx")
            self._dec = sess("decoder_model.onnx")
            past_path = os.path.join(self.model_dir, "decoder_with_past_model.onnx")
            self._dec_past = sess("decoder_with_past_model.onnx") \
                if os.path.isfile(past_path) else None

            self._tok = Tokenizer.from_file(os.path.join(self.model_dir, "tokenizer.json"))

            cfg_path = os.path.join(self.model_dir, "generation_config.json")
            if os.path.isfile(cfg_path):
                with open(cfg_path, encoding="utf-8") as fh:
                    cfg = json.load(fh)
                self.start_id = cfg.get("decoder_start_token_id", _DEFAULT_START)
                self.eos_id = cfg.get("eos_token_id", _DEFAULT_EOS)

            self._load_error = None
            return True
        except Exception as exc:
            self._load_error = "%s: %s" % (type(exc).__name__, exc)
            self._enc = None
            return False

    # -- generation ---------------------------------------------------
    def generate(self, text: str, max_new_tokens: int = 420,
                 max_source: int = 192) -> str:
        if not self.load():
            raise RuntimeError(self._load_error or "ONNX model unavailable")

        enc = self._tok.encode(text)
        ids = enc.ids[:max_source]
        input_ids = np.array([ids], dtype=np.int64)
        attn = np.ones_like(input_ids, dtype=np.int64)

        hidden = self._enc.run(None, {"input_ids": input_ids,
                                      "attention_mask": attn})[0]

        # -- first step: seeds the cache --------------------------------
        out_names = [o.name for o in self._dec.get_outputs()]
        outputs = self._dec.run(None, {
            "input_ids": np.array([[self.start_id]], dtype=np.int64),
            "encoder_hidden_states": hidden,
            "encoder_attention_mask": attn,
        })
        result = dict(zip(out_names, outputs))
        token = int(np.argmax(result["logits"][0, -1]))
        produced = [token]

        # present.N.* -> past_key_values.N.*  (encoder entries never change)
        cache = {k.replace("present", "past_key_values"): v
                 for k, v in result.items() if k.startswith("present")}

        if self._dec_past is None:
            # No cached graph: fall back to re-feeding the whole prefix.
            return self._generate_uncached(hidden, attn, produced, max_new_tokens)

        past_names = {i.name for i in self._dec_past.get_inputs()}
        cache = {k: v for k, v in cache.items() if k in past_names}
        past_out_names = [o.name for o in self._dec_past.get_outputs()]

        # -- remaining steps -------------------------------------------
        for _ in range(max_new_tokens - 1):
            if token == self.eos_id:
                break
            feed = dict(cache)
            feed["input_ids"] = np.array([[token]], dtype=np.int64)
            feed["encoder_attention_mask"] = attn

            outs = self._dec_past.run(None, feed)
            res = dict(zip(past_out_names, outs))
            token = int(np.argmax(res["logits"][0, -1]))
            if token == self.eos_id:
                break
            produced.append(token)

            # Only the decoder cache grows; encoder entries stay as they were.
            for name, value in res.items():
                if name.startswith("present"):
                    key = name.replace("present", "past_key_values")
                    if key in past_names:
                        cache[key] = value

        return self._tok.decode(produced, skip_special_tokens=True)

    def _generate_uncached(self, hidden, attn, produced, max_new_tokens) -> str:
        """Slower path used when no decoder_with_past graph was exported."""
        out_names = [o.name for o in self._dec.get_outputs()]
        while len(produced) < max_new_tokens:
            dec_ids = np.array([[self.start_id] + produced], dtype=np.int64)
            outs = self._dec.run(None, {
                "input_ids": dec_ids,
                "encoder_hidden_states": hidden,
                "encoder_attention_mask": attn,
            })
            logits = dict(zip(out_names, outs))["logits"]
            token = int(np.argmax(logits[0, -1]))
            if token == self.eos_id:
                break
            produced.append(token)
        return self._tok.decode(produced, skip_special_tokens=True)

    def info(self) -> dict:
        return {
            "backend": "onnx",
            "model_dir": self.model_dir,
            "available": self.available,
            "loaded": self._enc is not None,
            "cached_decoder": self._dec_past is not None,
            "error": self._load_error,
        }
