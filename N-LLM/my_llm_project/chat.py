#!/usr/bin/env python3
"""
Enterprise-grade async chat runner for local MiniTransformerLM inference.

Features
--------
- Type hints and comprehensive docstrings
- Async/await for I/O and CPU-bound work delegation
- Robust error handling and recovery (including retry/backoff)
- Security best practices (no hardcoded credentials; use env vars)
- Logging configuration and optional monitoring hooks
- Configurable timeouts and retry policies
- Modular architecture for unit testing
- PEP 8 compliant and performance-minded (runs model inference in executor)

Notes
-----
- Requires installed dependencies used in your training pipeline:
  - torch
  - tokenizers (optional; fallback provided)
- This script intentionally avoids printing for debug; use logging.
- CLI and env-var driven configuration provided.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import logging
import os
import re
import sys
import time
import unicodedata
from dataclasses import dataclass
from functools import wraps
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

# ---------------------------
# Configuration & Constants
# ---------------------------

DEFAULT_BASE_MODEL_DIR = Path(os.getenv("LLM_BASE_DIR", "C:/projects/N-LLM/model"))
DEFAULT_TOKENIZER_DIR = DEFAULT_BASE_MODEL_DIR / "tokenizer"
DEFAULT_WEIGHTS_DIR = DEFAULT_BASE_MODEL_DIR / "weights"
DEFAULT_CHECKPOINT_NAME = os.getenv("LLM_CHECKPOINT", "model_epoch_final.pt")
DEFAULT_MAX_NEW_TOKENS = int(os.getenv("LLM_MAX_NEW_TOKENS", "60"))
DEFAULT_TOP_K = int(os.getenv("LLM_TOP_K", "40"))
DEFAULT_TOP_P = float(os.getenv("LLM_TOP_P", "0.92"))
DEFAULT_TEMPERATURE = float(os.getenv("LLM_TEMPERATURE", "0.9"))
DEFAULT_NO_REPEAT_NGRAM = int(os.getenv("LLM_NO_REPEAT_NGRAM", "3"))
DEFAULT_REPETITION_PENALTY = float(os.getenv("LLM_REPETITION_PENALTY", "1.15"))

# Timeout in seconds for heavy operations (tokenizer load, model generation)
DEFAULT_IO_TIMEOUT = float(os.getenv("LLM_IO_TIMEOUT", "30.0"))
DEFAULT_GEN_TIMEOUT = float(os.getenv("LLM_GEN_TIMEOUT", "30.0"))

# Concurrency: number of workers (for CPU inference in executor)
DEFAULT_WORKERS = int(os.getenv("LLM_WORKERS", "1"))

# Logging
LOG_LEVEL = os.getenv("LLM_LOG_LEVEL", "INFO").upper()

# Monitoring hook name to call when a response is produced. You can set env var to a module:function
MONITORING_HOOK = os.getenv("LLM_MONITORING_HOOK", "")

# ------------
# Utilities
# ------------

logger = logging.getLogger("llm.chat")
logging.basicConfig(
    level=LOG_LEVEL,
    format="%(asctime)s %(levelname)s %(name)s %(message)s",
    handlers=[logging.StreamHandler(sys.stdout)],
)

# Safe write to stdout for languages/characters windows can't encode
def safe_write_stdout(text: str) -> None:
    """
    Write text to stdout using UTF-8 encoding safely (avoids UnicodeEncodeError).
    """
    try:
        sys.stdout.write(text)
        sys.stdout.flush()
    except UnicodeEncodeError:
        try:
            sys.stdout.buffer.write(text.encode("utf-8", errors="replace"))
            sys.stdout.buffer.flush()
        except Exception:
            # As last resort, strip non-ascii
            sys.stdout.write(text.encode("ascii", errors="replace").decode("ascii"))
            sys.stdout.flush()


def sanitize_input(text: str) -> str:
    """
    Sanitize user input: strip dangerous characters/trailing spaces and remove
    prompt-like prefixes that may cause the model to echo them.
    """
    if not text:
        return ""
    # Normalize and remove control characters
    text = unicodedata.normalize("NFKC", text)
    text = re.sub(r"[\x00-\x1f\x7f-\x9f]", "", text)
    # Remove leading "You:" / "User:" markers
    text = re.sub(r"^\s*(You|User|U|Me)\s*:\s*", "", text, flags=re.I)
    return text.strip()


def sanitize_output(text: str, max_repeat: int = 5) -> str:
    """
    Sanitize model output: normalize, remove control characters and collapse long repeats.
    """
    text = unicodedata.normalize("NFKC", text)
    text = re.sub(r"[\x00-\x1f\x7f-\x9f]", "", text)
    # Collapse extreme character repetition
    text = re.sub(r"(.)\1{"+str(max_repeat)+",}", lambda m: m.group(1) * max_repeat, text)
    # Remove replacement glyphs
    text = text.replace("\ufffd", "")
    return text.strip()


def async_retry(
    attempts: int = 3,
    initial_delay: float = 0.5,
    max_delay: float = 5.0,
    factor: float = 2.0,
    allowed_exceptions: Tuple[type, ...] = (Exception,),
) -> Callable:
    """
    Async retry decorator with exponential backoff.

    Parameters
    ----------
    attempts :
        Number of attempts (including first call).
    initial_delay :
        Delay in seconds before first retry.
    max_delay :
        Max delay between retries.
    factor :
        Backoff factor.
    allowed_exceptions :
        Exceptions to catch and retry on.
    """

    def decorator(func: Callable) -> Callable:
        @wraps(func)
        async def wrapper(*args: Any, **kwargs: Any) -> Any:
            delay = initial_delay
            last_exc: Optional[BaseException] = None
            for attempt in range(1, attempts + 1):
                try:
                    return await func(*args, **kwargs)
                except allowed_exceptions as exc:
                    last_exc = exc
                    if attempt == attempts:
                        logger.exception(
                            "Operation failed after %d attempts: %s", attempts, exc
                        )
                        raise
                    else:
                        logger.warning(
                            "Transient error on attempt %d/%d: %s. Retrying in %.2fs",
                            attempt,
                            attempts,
                            exc,
                            delay,
                        )
                        await asyncio.sleep(delay)
                        delay = min(delay * factor, max_delay)
            # Should not reach here
            if last_exc:
                raise last_exc
            raise RuntimeError("Retry wrapper exited unexpectedly")

        return wrapper

    return decorator


# ---------------------------
# Tokenizer Wrapper
# ---------------------------

class TokenizerWrapper:
    """
    Wrapper that exposes a consistent encode/decode API for multiple tokenizer backends.
    Supports:
    - tokenizers.Tokenizer (tokenizer.json)
    - tokenizers.ByteLevelBPETokenizer (vocab + merges)
    - fallback whitespace tokenizer
    """

    def __init__(self, tokenizer_dir: Path):
        self.tokenizer_dir = tokenizer_dir
        self._encode: Callable[[str], List[int]] = lambda s: []
        self._decode: Callable[[Iterable[int]], str] = lambda ids: ""
        self.vocab_size: int = 0
        self.eos_token_id: Optional[int] = None

    async def load(self, timeout: float = DEFAULT_IO_TIMEOUT) -> None:
        """
        Asynchronously load tokenizer from disk. Timeout protected.
        """
        return await asyncio.wait_for(self._load_impl(), timeout=timeout)

    @async_retry(attempts=2, initial_delay=0.2, max_delay=1.0)
    async def _load_impl(self) -> None:
        # import lazily to avoid heavy imports at module import time
        try:
            from tokenizers import Tokenizer as HFTokenizer  # type: ignore
            from tokenizers import processors  # noqa: F401
        except Exception:
            HFTokenizer = None  # type: ignore

        try:
            from tokenizers import ByteLevelBPETokenizer  # type: ignore
        except Exception:
            ByteLevelBPETokenizer = None  # type: ignore

        tok_json = self.tokenizer_dir / "tokenizer.json"
        vocab_file = self.tokenizer_dir / "vocab.json"
        merges_file = self.tokenizer_dir / "merges.txt"

        # Try tokenizer.json (preferred)
        if tok_json.exists() and HFTokenizer is not None:
            try:
                tok = HFTokenizer.from_file(str(tok_json))
                self._encode = lambda s: tok.encode(s).ids
                self._decode = lambda ids: tok.decode(list(ids))
                self.vocab_size = tok.get_vocab_size()
                try:
                    self.eos_token_id = tok.token_to_id("")  # type: ignore
                except Exception:
                    self.eos_token_id = None
                logger.info("Loaded tokenizer from %s", tok_json)
                return
            except Exception as exc:  # include parse errors
                logger.warning("tokenizer.json exists but failed to load: %s", exc)

        # Try vocab + merges (ByteLevelBPETokenizer)
        if vocab_file.exists() and merges_file.exists() and ByteLevelBPETokenizer is not None:
            try:
                # support versions that accept files in constructor or require from_file
                try:
                    bpe = ByteLevelBPETokenizer(str(vocab_file), str(merges_file))
                except TypeError:
                    bpe = ByteLevelBPETokenizer()
                    bpe.from_file(str(vocab_file), str(merges_file))
                self._encode = lambda s: bpe.encode(s).ids
                self._decode = lambda ids: bpe.decode(list(ids))
                self.vocab_size = bpe.get_vocab_size()
                try:
                    self.eos_token_id = bpe.token_to_id("")  # type: ignore
                except Exception:
                    self.eos_token_id = None
                logger.info("Loaded BPE tokenizer from %s + %s", vocab_file, merges_file)
                return
            except Exception as exc:
                logger.warning("Failed to load vocab+merges tokenizer: %s", exc)

        # Fallback whitespace tokenizer (keeps system functional)
        logger.warning("No tokenizer files found; using whitespace fallback tokenizer")
        self._vocab_map: Dict[str, int] = {}

        def encode_ws(s: str) -> List[int]:
            ids: List[int] = []
            for tok in s.split():
                if tok not in self._vocab_map:
                    self._vocab_map[tok] = len(self._vocab_map) + 1
                ids.append(self._vocab_map[tok])
            return ids

        def decode_ws(ids: Iterable[int]) -> str:
            return " ".join(f"<tok{int(i)}>" for i in ids)

        self._encode = encode_ws
        self._decode = decode_ws
        self.vocab_size = max(32000, len(self._vocab_map))
        self.eos_token_id = None

    def encode(self, text: str) -> List[int]:
        """
        Synchronous encode wrapper.
        Designed to be lightweight and fast; safe to call within executor.
        """
        return self._encode(text)

    def decode(self, ids: Iterable[int]) -> str:
        """Synchronous decode wrapper."""
        return self._decode(ids)


# ---------------------------
# Model Wrapper
# ---------------------------

class MiniTransformerLM(nn.Module):
    """
    Minimal transformer architecture used for training in this project.
    This should be compatible with the training-time model.
    """

    def __init__(
        self,
        vocab_size: int,
        embed_dim: int,
        num_heads: int,
        num_layers: int,
        ff_dim: int,
        max_len: int,
        pad_token_id: int = 0,
    ):
        super().__init__()
        self.token_embedding = nn.Embedding(vocab_size, embed_dim, padding_idx=pad_token_id)
        self.position_embedding = nn.Embedding(max_len, embed_dim)
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=embed_dim,
            nhead=num_heads,
            dim_feedforward=ff_dim,
            activation="gelu",
            batch_first=True,
        )
        self.encoder = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)
        self.ln_f = nn.LayerNorm(embed_dim)
        self.head = nn.Linear(embed_dim, vocab_size, bias=False)

    def forward(self, input_ids: torch.Tensor, attention_mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        """
        Forward pass returns logits of shape (batch, seq_len, vocab_size).
        """
        b, t = input_ids.size()
        positions = torch.arange(0, t, device=input_ids.device).unsqueeze(0).expand(b, t)
        x = self.token_embedding(input_ids) + self.position_embedding(positions)
        src_key_padding_mask: Optional[torch.Tensor] = None
        if attention_mask is not None:
            src_key_padding_mask = attention_mask.eq(0)
        x = self.encoder(x, src_key_padding_mask=src_key_padding_mask)
        x = self.ln_f(x)
        logits = self.head(x)
        return logits


@dataclass
class ModelInfo:
    """
    Inferred or configured model parameters.
    """
    vocab_size: int
    embed_dim: int
    num_heads: int
    num_layers: int
    ff_dim: int
    max_len: int


class ModelWrapper:
    """
    Handles model construction and safe weight loading. Loads checkpoint files with
    possible checkpoint wrapper formats (e.g. {"model": state_dict, ...}).
    """

    def __init__(self, weights_dir: Path, checkpoint_name: str = DEFAULT_CHECKPOINT_NAME, device: Optional[torch.device] = None):
        self.weights_dir = weights_dir
        self.checkpoint_name = checkpoint_name
        self.device = device or (torch.device("cuda") if torch.cuda.is_available() else torch.device("cpu"))
        self.model: Optional[MiniTransformerLM] = None
        self.info: Optional[ModelInfo] = None

    def _find_checkpoint(self) -> Optional[Path]:
        candidate = self.weights_dir / self.checkpoint_name
        if candidate.exists():
            return candidate
        if not self.weights_dir.exists():
            return None
        pts = sorted(self.weights_dir.glob("*.pt"), key=lambda p: p.stat().st_mtime)
        return pts[-1] if pts else None

    async def load(self, tokenizer_vocab_size: int, timeout: float = DEFAULT_IO_TIMEOUT) -> None:
        """
        Async load model and weights. This offloads heavy tasks via run_in_executor.
        """
        ckpt_path = await asyncio.get_event_loop().run_in_executor(None, self._find_checkpoint)
        if ckpt_path is None:
            raise FileNotFoundError(f"No checkpoint (.pt) found in {self.weights_dir}")
        logger.info("Found checkpoint %s", ckpt_path)
        # load checkpoint in executor to avoid blocking
        checkpoint = await asyncio.get_event_loop().run_in_executor(None, torch.load, str(ckpt_path), {"map_location": "cpu"})
        # extract state dict
        if isinstance(checkpoint, dict) and "model" in checkpoint and isinstance(checkpoint["model"], dict):
            state = checkpoint["model"]
        elif isinstance(checkpoint, dict):
            state = checkpoint
        else:
            raise ValueError("Unsupported checkpoint format: expected dict or wrapper with 'model' key")
        # infer model params from state
        info = await asyncio.get_event_loop().run_in_executor(None, self._infer_model_info, state, tokenizer_vocab_size)
        self.info = info
        # construct model
        self.model = MiniTransformerLM(
            vocab_size=info.vocab_size,
            embed_dim=info.embed_dim,
            num_heads=info.num_heads,
            num_layers=info.num_layers,
            ff_dim=info.ff_dim,
            max_len=info.max_len,
        ).to(self.device)
        # attempt strict load; fallback to strict=False
        try:
            self.model.load_state_dict(state)
            logger.info("Loaded checkpoint into model with strict=True")
        except Exception as exc:
            logger.warning("Strict state_dict load failed (%s); attempting non-strict load", exc)
            # Attempt key mapping for common mismatches then non-strict load
            mapped = await asyncio.get_event_loop().run_in_executor(None, self._attempt_key_mapping, state)
            try:
                self.model.load_state_dict(mapped)
                logger.info("Loaded mapped state_dict strict=True")
            except Exception as exc2:
                logger.info("Mapped strict load failed (%s). Trying strict=False", exc2)
                self.model.load_state_dict(state, strict=False)
                logger.info("Loaded checkpoint with strict=False")

    @staticmethod
    def _infer_model_info(state: Dict[str, Any], tokenizer_vocab_size: int) -> ModelInfo:
        """
        Infer basic model params from state dict keys/shapes.
        This inference is heuristic and may be overridden by explicit config.
        """
        # vocab and embed size
        if "head.weight" in state:
            vocab_size = int(state["head.weight"].shape[0])
            embed_dim = int(state["head.weight"].shape[1])
        elif "token_embedding.weight" in state:
            vocab_size = int(state["token_embedding.weight"].shape[0])
            embed_dim = int(state["token_embedding.weight"].shape[1])
        else:
            vocab_size = tokenizer_vocab_size
            embed_dim = 192
        # position embedding length
        if "position_embedding.weight" in state:
            max_len = int(state["position_embedding.weight"].shape[0])
        else:
            max_len = 256
        # layers
        layer_idxs = set()
        for k in state.keys():
            m = re.match(r"encoder\.layers\.(\d+)\.", k)
            if m:
                layer_idxs.add(int(m.group(1)))
        num_layers = max(layer_idxs) + 1 if layer_idxs else 3
        # ff dim
        ff_dim = int(state.get("encoder.layers.0.linear1.weight", torch.zeros((embed_dim * 4, embed_dim))).shape[0])
        # infer heads: choose common divisor
        num_heads = 1
        for c in (16, 12, 8, 6, 4, 3, 2, 1):
            if embed_dim % c == 0:
                num_heads = c
                break
        return ModelInfo(
            vocab_size=int(vocab_size),
            embed_dim=int(embed_dim),
            num_heads=int(num_heads),
            num_layers=int(num_layers),
            ff_dim=int(ff_dim),
            max_len=int(max_len),
        )

    @staticmethod
    def _attempt_key_mapping(state: Dict[str, Any]) -> Dict[str, Any]:
        """
        Attempt to map common key names between naming schemes.
        This returns a new dict extending the original state with mapped keys.
        """
        mapped = dict(state)
        aliases = [
            ("token_embedding.weight", "transformer.wte.weight"),
            ("position_embedding.weight", "transformer.wpe.weight"),
            ("head.weight", "lm_head.weight"),
            ("encoder.layers.", "transformer.h."),
        ]
        # exact mappings
        for a, b in aliases:
            for k in list(state.keys()):
                if k.startswith(a) and not k.replace(a, b) in mapped:
                    mapped_key = k.replace(a, b)
                    mapped[mapped_key] = state[k]
        return mapped


# ---------------------------
# Generation utilities
# ---------------------------

def top_k_top_p_filtering_logits(
    logits: torch.Tensor, top_k: int = DEFAULT_TOP_K, top_p: float = DEFAULT_TOP_P
) -> torch.Tensor:
    """
    Apply top-k and nucleus (top-p) filtering to 1D logits tensor.
    """
    top_k = min(top_k, logits.size(-1))
    if top_k > 0:
        kth_value = torch.topk(logits, top_k).values[-1]
        logits[logits < kth_value] = -float("Inf")
    if top_p < 1.0:
        sorted_logits, sorted_idx = torch.sort(logits, descending=True)
        cumulative_probs = torch.softmax(sorted_logits, dim=-1).cumsum(dim=-1)
        sorted_to_remove = cumulative_probs > top_p
        # shift right to keep at least one token
        sorted_to_remove[..., 1:] = sorted_to_remove[..., :-1].clone()
        sorted_to_remove[..., 0] = False
        indices_to_remove = sorted_idx[sorted_to_remove]
        logits[indices_to_remove] = -float("Inf")
    return logits


def apply_repetition_penalty_logits(logits: torch.Tensor, generated_ids: List[int], penalty: float) -> torch.Tensor:
    """
    Apply repetition penalty by scaling logits of already generated tokens.
    """
    if penalty == 1.0 or not generated_ids:
        return logits
    for gid in set(generated_ids):
        if 0 <= gid < logits.size(-1):
            logits[gid] = logits[gid] / penalty
    return logits


def enforce_no_repeat_ngram_logits(logits: torch.Tensor, generated_ids: List[int], n: int) -> torch.Tensor:
    """
    Enforce no-repeat-n-gram by suppressing tokens that would complete an n-gram
    that already appeared.
    """
    if n <= 0 or len(generated_ids) < n - 1:
        return logits
    ngram_map: Dict[Tuple[int, ...], set] = {}
    seq = list(generated_ids)
    L = len(seq)
    for i in range(L - n + 1):
        key = tuple(seq[i : i + n - 1])
        banned = seq[i + n - 1]
        ngram_map.setdefault(key, set()).add(banned)
    context = tuple(seq[-(n - 1) :]) if n > 1 else tuple()
    banned = ngram_map.get(context, set())
    for tok in banned:
        if 0 <= tok < logits.size(-1):
            logits[tok] = -float("Inf")
    return logits


# ---------------------------
# Monitoring hook loader
# ---------------------------

def call_monitoring_hook(event: str, payload: Dict[str, Any]) -> None:
    """
    Optional monitoring hook that calls a user-defined function by module:function path
    supplied in MONITORING_HOOK environment variable (e.g. 'mymodule:myhook').
    The hook should accept (event: str, payload: dict).
    """
    if not MONITORING_HOOK:
        return
    try:
        module_name, func_name = MONITORING_HOOK.split(":", 1)
        module = __import__(module_name, fromlist=[func_name])
        func = getattr(module, func_name)
        if callable(func):
            try:
                func(event, payload)
            except Exception as exc:
                logger.exception("Monitoring hook raised error: %s", exc)
    except Exception as exc:
        logger.exception("Failed to invoke monitoring hook %r: %s", MONITORING_HOOK, exc)


# ---------------------------
# Chat Server (Async)
# ---------------------------

class ChatServer:
    """
    Async chat server that coordinates tokenizer, model and generation loop.
    Designed to be modular and testable.
    """

    def __init__(
        self,
        tokenizer: TokenizerWrapper,
        model_wrapper: ModelWrapper,
        *,
        max_new_tokens: int = DEFAULT_MAX_NEW_TOKENS,
        top_k: int = DEFAULT_TOP_K,
        top_p: float = DEFAULT_TOP_P,
        temperature: float = DEFAULT_TEMPERATURE,
        no_repeat_ngram_size: int = DEFAULT_NO_REPEAT_NGRAM,
        repetition_penalty: float = DEFAULT_REPETITION_PENALTY,
        gen_timeout: float = DEFAULT_GEN_TIMEOUT,
        workers: int = DEFAULT_WORKERS,
    ):
        self.tokenizer = tokenizer
        self.model_wrapper = model_wrapper
        self.max_new_tokens = max_new_tokens
        self.top_k = top_k
        self.top_p = top_p
        self.temperature = temperature
        self.no_repeat_ngram_size = no_repeat_ngram_size
        self.repetition_penalty = repetition_penalty
        self.gen_timeout = gen_timeout
        self.workers = workers

        # executor for CPU-bound inference (configurable concurrency)
        self._executor = asyncio.get_event_loop().run_in_executor

    async def start(self) -> None:
        """
        Ensure tokenizer and model are loaded.
        """
        logger.info("Starting ChatServer: loading tokenizer and model")
        await asyncio.wait_for(self.tokenizer.load(), timeout=DEFAULT_IO_TIMEOUT)
        await asyncio.wait_for(self.model_wrapper.load(self.tokenizer.vocab_size), timeout=DEFAULT_IO_TIMEOUT)
        logger.info("ChatServer ready (device=%s)", self.model_wrapper.device)

    async def generate(self, user_text: str) -> str:
        """
        Public async generate API. Sanitizes input and runs generation in executor.
        Uses timeout and monitoring hooks.
        """
        sanitized = sanitize_input(user_text)
        logger.debug("Sanitized user input: %s", sanitized[:200])

        # encode in executor (tokenizers might be CPU-bound)
        try:
            input_ids: List[int] = await asyncio.get_event_loop().run_in_executor(None, self.tokenizer.encode, sanitized)
        except Exception as exc:
            logger.exception("Tokenizer encode failed: %s", exc)
            raise

        # run generation in executor with timeout
        try:
            result = await asyncio.wait_for(
                asyncio.get_event_loop().run_in_executor(None, self._generate_sync, input_ids),
                timeout=self.gen_timeout,
            )
            # Post-process
            cleaned = sanitize_output(result)
            # monitoring
            call_monitoring_hook("response_generated", {"prompt": sanitized, "response": cleaned})
            return cleaned
        except asyncio.TimeoutError:
            logger.error("Generation timed out after %.2f sec", self.gen_timeout)
            raise
        except Exception as exc:
            logger.exception("Generation failed: %s", exc)
            raise

    def _generate_sync(self, input_ids: List[int]) -> str:
        """
        Synchronous generation executed in a thread/process executor.
        This function directly interacts with the PyTorch model.
        """
        # Basic runtime validation
        if self.model_wrapper.model is None or self.model_wrapper.info is None:
            raise RuntimeError("Model not loaded")

        model = self.model_wrapper.model
        device = self.model_wrapper.device

        # Ensure tensor is on correct device
        gen_ids = list(input_ids)

        # generation loop (autoregressive)
        for _ in range(self.max_new_tokens):
            input_tensor = torch.tensor([gen_ids], dtype=torch.long, device=device)
            with torch.no_grad():
                logits = model(input_tensor)  # (1, T, V)
            next_logits = logits[0, -1, :].float().cpu()
            # apply repetition penalty / ngram block
            next_logits = apply_repetition_penalty_logits(next_logits, gen_ids, self.repetition_penalty)
            next_logits = enforce_no_repeat_ngram_logits(next_logits, gen_ids, self.no_repeat_ngram_size)
            # temperature
            if self.temperature != 1.0:
                next_logits = next_logits / max(1e-8, float(self.temperature))
            # top-k/top-p filtering
            filtered = top_k_top_p_filtering_logits(next_logits, top_k=self.top_k, top_p=self.top_p)
            probs = F.softmax(filtered, dim=-1)
            if torch.any(torch.isfinite(probs)) and probs.sum() > 0:
                # clamp probabilities for numerical stability
                probs = probs.clamp(min=1e-9)
                next_token = int(torch.multinomial(probs, num_samples=1).item())
            else:
                # fallback to greedy
                next_token = int(torch.argmax(next_logits).item())
            gen_ids.append(next_token)
            # optional early stop if EOS present
            eos = self.tokenizer.eos_token_id
            if eos is not None and next_token == eos:
                break

        # ensure generated ids are within vocab range
        max_id = self.tokenizer.vocab_size - 1 if self.tokenizer.vocab_size and self.tokenizer.vocab_size > 0 else None
        if max_id is not None:
            safe_ids = [i if (0 <= i <= max_id) else max_id for i in gen_ids]
        else:
            safe_ids = gen_ids

        # decode (may raise)
        text = self.tokenizer.decode(safe_ids)
        return text


# ---------------------------
# CLI Entrypoint
# ---------------------------

async def _cli_loop(server: ChatServer) -> None:
    """
    Minimal interactive CLI implemented with async input (runs blocking input in executor).
    Avoids print debug statements; uses safe_write_stdout for output.
    """
    loop = asyncio.get_event_loop()
    safe_write_stdout("Mini-LLM chat (type 'exit' to quit)\n")
    while True:
        # read user input using blocking call in executor
        user_text = await loop.run_in_executor(None, sys.stdin.readline)
        if user_text is None:
            break
        user_text = user_text.rstrip("\n")
        if user_text.strip().lower() in ("exit", "quit", "bye"):
            safe_write_stdout("Goodbye\n")
            break
        if not user_text.strip():
            continue
        try:
            resp = await server.generate(user_text)
            safe_write_stdout(f"AI: {resp}\n")
        except Exception as exc:
            logger.exception("Chat generation error: %s", exc)
            safe_write_stdout("AI: <internal error>\n")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Enterprise-grade async chat runner for local MiniTransformerLM")
    parser.add_argument("--base-dir", type=Path, default=DEFAULT_BASE_MODEL_DIR, help="Base model directory containing tokenizer/ and weights/")
    parser.add_argument("--checkpoint", type=str, default=DEFAULT_CHECKPOINT_NAME, help="Checkpoint file name (in weights/)")
    parser.add_argument("--workers", type=int, default=DEFAULT_WORKERS, help="Number of thread workers for inference executor (not used directly here)")
    parser.add_argument("--gen-timeout", type=float, default=DEFAULT_GEN_TIMEOUT, help="Timeout (s) for generation per request")
    parser.add_argument("--log-level", type=str, default=LOG_LEVEL, help="Logging level")
    return parser.parse_args()


def configure_logging(level: str) -> None:
    root = logging.getLogger()
    root.setLevel(level)
    for h in root.handlers:
        h.setLevel(level)
    logger.setLevel(level)


async def main(argv: Optional[List[str]] = None) -> None:
    args = parse_args() if argv is None else parse_args()
    configure_logging(args.log_level)
    base_dir = Path(args.base_dir)
    tokenizer_dir = base_dir / "tokenizer"
    weights_dir = base_dir / "weights"

    tokenizer = TokenizerWrapper(tokenizer_dir)
    model_wrapper = ModelWrapper(weights_dir, checkpoint_name=args.checkpoint)

    server = ChatServer(
        tokenizer=tokenizer,
        model_wrapper=model_wrapper,
        gen_timeout=args.gen_timeout,
        workers=args.workers,
    )

    try:
        await server.start()
    except Exception:
        logger.exception("Failed to start ChatServer")
        return

    # Run CLI loop
    try:
        await _cli_loop(server)
    except Exception:
        logger.exception("CLI loop failed")
    finally:
        logger.info("Shutting down ChatServer")


if __name__ == "__main__":
    try:
        asyncio.run(main())
    except KeyboardInterrupt:
        logger.info("Interrupted by user")
    except Exception:
        logger.exception("Fatal error in main")
