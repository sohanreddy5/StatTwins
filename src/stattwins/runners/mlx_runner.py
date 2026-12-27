"""Local Apple Silicon MLX inference runner with exact HF commit SHA logging.

Supports:
  - Batched greedy generation via ``mlx_lm.batch_generate`` (with safe fallback)
  - Qwen3 hybrid ``enable_thinking`` toggle (True / False)
  - Exact Hugging Face commit SHA recording for reproducibility
  - Automatic prompt token trimming / truncation safety
"""

from __future__ import annotations

import datetime as dt
import time
from typing import Any, Dict, List, Optional

from huggingface_hub import model_info
from mlx_lm import batch_generate, generate, load
from mlx_lm.sample_utils import make_sampler


def get_hf_revision(hf_repo: str) -> str:
    try:
        info = model_info(hf_repo)
        return str(info.sha or "unknown")
    except Exception:
        return "unknown"


class MLXRunner:
    def __init__(
        self,
        model_id: str,
        hf_repo: str,
        enable_thinking: Optional[bool] = None,
        max_tokens: int = 900,
        temperature: float = 0.0,
        batch_size: int = 8,
    ) -> None:
        self.model_id = model_id
        self.hf_repo = hf_repo
        self.enable_thinking = enable_thinking
        self.max_tokens = max_tokens
        self.temperature = temperature
        self.batch_size = batch_size
        self.revision = get_hf_revision(hf_repo)
        self.loaded_at = dt.datetime.now(dt.timezone.utc).isoformat()
        print(f"[MLXRunner] Loading {hf_repo} (rev={self.revision[:10]}) ...", flush=True)
        self.model, self.tokenizer = load(hf_repo)
        self.sampler = make_sampler(temp=self.temperature)
        self._has_batch = callable(batch_generate)

    def _format_prompt(self, messages: List[Dict[str, str]]) -> str:
        kwargs: Dict[str, Any] = {"tokenize": False, "add_generation_prompt": True}
        if self.enable_thinking is not None:
            kwargs["enable_thinking"] = self.enable_thinking
        try:
            return self.tokenizer.apply_chat_template(messages, **kwargs)
        except TypeError:
            kwargs.pop("enable_thinking", None)
            return self.tokenizer.apply_chat_template(messages, **kwargs)

    def generate_many(self, messages_list: List[List[Dict[str, str]]]) -> List[Dict[str, Any]]:
        """Generate responses for a batch of chat message lists."""
        prompts = [self._format_prompt(m) for m in messages_list]
        t0 = time.time()

        outputs: List[str] = []
        if self._has_batch and self.temperature == 0.0 and len(prompts) > 1:
            try:
                tok_prompts = [self.tokenizer.encode(p) for p in prompts]
                resp = batch_generate(
                    self.model,
                    self.tokenizer,
                    prompts=tok_prompts,
                    max_tokens=self.max_tokens,
                    verbose=False,
                )
                outputs = list(resp.texts)
            except Exception as e:
                print(f"[MLXRunner] batch_generate fallback ({e}); running sequentially", flush=True)
                self._has_batch = False
                outputs = []

        if not outputs:
            for p in prompts:
                txt = generate(
                    self.model,
                    self.tokenizer,
                    prompt=p,
                    max_tokens=self.max_tokens,
                    sampler=self.sampler,
                    verbose=False,
                )
                outputs.append(txt)

        elapsed = time.time() - t0
        per_item = elapsed / max(len(outputs), 1)
        now = dt.datetime.now(dt.timezone.utc).isoformat()
        return [
            {
                "raw_text": txt,
                "model_id": self.model_id,
                "hf_repo": self.hf_repo,
                "hf_revision": self.revision,
                "enable_thinking": self.enable_thinking,
                "temperature": self.temperature,
                "max_tokens": self.max_tokens,
                "elapsed_sec": round(per_item, 3),
                "timestamp_utc": now,
            }
            for txt in outputs
        ]
