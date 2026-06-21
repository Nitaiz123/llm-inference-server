"""
Continuous Batching Engine.

Traditional batching (static batching) waits until a full batch is assembled
before starting inference. This wastes GPU time when requests have different
lengths — shorter sequences finish early but must wait for the longest.

Continuous batching (also called in-flight batching, used by vLLM and TGI)
solves this by:
  1. Maintaining a pool of active "sequences" being decoded
  2. After each decoding step, finished sequences are evicted and new ones
     are inserted into the batch
  3. The batch size stays roughly constant, maximizing GPU utilization

This implementation supports:
  - Dynamic batch assembly from a request queue
  - Per-sequence KV cache management
  - Sequence eviction on completion (EOS token or max_new_tokens)
  - Priority scheduling (FIFO + priority queue)
  - Metrics collection (throughput, latency, queue depth)

References:
  - Orca: A Distributed Serving System for Transformer-Based Generative Models (Yu et al., 2022)
  - vLLM: Efficient Memory Management for Large Language Model Serving (Kwon et al., 2023)
"""

from __future__ import annotations

import asyncio
import time
import uuid
from dataclasses import dataclass, field
from enum import Enum
from typing import AsyncIterator, Dict, List, Optional, Tuple

import torch


class SequenceStatus(Enum):
    WAITING = "waiting"
    RUNNING = "running"
    FINISHED = "finished"
    ABORTED = "aborted"


@dataclass
class GenerationConfig:
    """Parameters controlling text generation."""
    max_new_tokens: int = 256
    temperature: float = 1.0
    top_p: float = 1.0
    top_k: int = 0
    repetition_penalty: float = 1.0
    do_sample: bool = True
    eos_token_id: int = 2
    pad_token_id: int = 0
    stop_sequences: List[List[int]] = field(default_factory=list)


@dataclass
class InferenceRequest:
    """A single inference request submitted to the server."""
    request_id: str
    prompt_token_ids: List[int]
    generation_config: GenerationConfig
    priority: int = 0               # Higher = more urgent
    arrival_time: float = field(default_factory=time.time)

    # Output
    output_token_ids: List[int] = field(default_factory=list)
    status: SequenceStatus = SequenceStatus.WAITING
    start_time: Optional[float] = None
    finish_time: Optional[float] = None

    @property
    def prompt_len(self) -> int:
        return len(self.prompt_token_ids)

    @property
    def output_len(self) -> int:
        return len(self.output_token_ids)

    @property
    def total_len(self) -> int:
        return self.prompt_len + self.output_len

    @property
    def ttft(self) -> Optional[float]:
        """Time to first token (seconds)."""
        if self.start_time and self.arrival_time:
            return self.start_time - self.arrival_time
        return None

    @property
    def latency(self) -> Optional[float]:
        """Total generation latency (seconds)."""
        if self.finish_time and self.arrival_time:
            return self.finish_time - self.arrival_time
        return None

    def is_finished(self) -> bool:
        return self.status in (SequenceStatus.FINISHED, SequenceStatus.ABORTED)


@dataclass
class SequenceGroup:
    """
    A group of sequences sharing the same prompt (for beam search / parallel sampling).
    In simple greedy/sampling mode, each group has exactly one sequence.
    """
    group_id: str
    sequences: List[InferenceRequest]
    result_future: asyncio.Future


class KVCacheBlock:
    """
    A block of KV cache memory for a single sequence.

    In production systems (vLLM), this uses paged memory management.
    Here we use a simpler per-sequence allocation.
    """

    def __init__(self, num_layers: int, num_kv_heads: int, head_dim: int,
                 max_seq_len: int, device: torch.device):
        self.num_layers = num_layers
        dtype = torch.float32
        # Shape: [num_layers, 2, num_kv_heads, max_seq_len, head_dim]
        # The '2' is for keys and values
        self._data = torch.zeros(
            num_layers, 2, num_kv_heads, max_seq_len, head_dim,
            device=device, dtype=dtype
        )
        self._seq_len = 0

    def get_kv(self, layer_idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
        k = self._data[layer_idx, 0, :, :self._seq_len, :]
        v = self._data[layer_idx, 1, :, :self._seq_len, :]
        return k, v

    def append_kv(self, layer_idx: int, k: torch.Tensor, v: torch.Tensor) -> None:
        new_len = k.shape[-2]
        end = self._seq_len + new_len
        self._data[layer_idx, 0, :, self._seq_len:end, :] = k
        self._data[layer_idx, 1, :, self._seq_len:end, :] = v
        if layer_idx == self.num_layers - 1:
            self._seq_len = end

    @property
    def seq_len(self) -> int:
        return self._seq_len

    def memory_mb(self) -> float:
        return self._data.numel() * self._data.element_size() / (1024 * 1024)


class Scheduler:
    """
    Request scheduler for continuous batching.

    Maintains:
      - A waiting queue of requests not yet started
      - A running set of active sequences being decoded
      - Eviction logic when the running batch is full
    """

    def __init__(self, max_batch_size: int = 8, max_tokens_per_batch: int = 4096):
        self.max_batch_size = max_batch_size
        self.max_tokens_per_batch = max_tokens_per_batch
        self._waiting: List[InferenceRequest] = []
        self._running: List[InferenceRequest] = []

    def add_request(self, request: InferenceRequest) -> None:
        """Add a new request to the waiting queue."""
        # Priority queue: higher priority first, then FIFO
        insert_idx = len(self._waiting)
        for i, r in enumerate(self._waiting):
            if request.priority > r.priority:
                insert_idx = i
                break
        self._waiting.insert(insert_idx, request)

    def schedule(self) -> Tuple[List[InferenceRequest], List[InferenceRequest]]:
        """
        Determine which sequences to run in the next step.

        Returns:
            (running, preempted): sequences to run, sequences preempted
        """
        # Evict finished sequences from running
        still_running = [r for r in self._running if not r.is_finished()]
        self._running = still_running

        # Admit new requests from waiting queue
        while self._waiting and len(self._running) < self.max_batch_size:
            # Check token budget
            total_tokens = sum(r.total_len for r in self._running)
            candidate = self._waiting[0]
            if total_tokens + candidate.prompt_len > self.max_tokens_per_batch:
                break
            req = self._waiting.pop(0)
            req.status = SequenceStatus.RUNNING
            req.start_time = time.time()
            self._running.append(req)

        return list(self._running), []

    @property
    def waiting_count(self) -> int:
        return len(self._waiting)

    @property
    def running_count(self) -> int:
        return len(self._running)

    def stats(self) -> dict:
        return {
            "waiting": self.waiting_count,
            "running": self.running_count,
        }


class SamplingEngine:
    """
    Token sampling strategies.

    Supports:
      - Greedy decoding (argmax)
      - Temperature sampling
      - Top-p (nucleus) sampling
      - Top-k sampling
      - Repetition penalty
    """

    @staticmethod
    def sample(
        logits: torch.Tensor,
        config: GenerationConfig,
        generated_ids: Optional[List[int]] = None,
    ) -> int:
        """
        Sample the next token from logits.

        Args:
            logits: [vocab_size] tensor of unnormalized log probabilities
            config: Generation configuration
            generated_ids: Previously generated token IDs (for repetition penalty)

        Returns:
            The sampled token ID
        """
        # Apply repetition penalty
        if config.repetition_penalty != 1.0 and generated_ids:
            for token_id in set(generated_ids):
                if logits[token_id] < 0:
                    logits[token_id] *= config.repetition_penalty
                else:
                    logits[token_id] /= config.repetition_penalty

        if not config.do_sample or config.temperature == 0:
            return logits.argmax().item()

        # Apply temperature
        logits = logits / config.temperature

        # Apply top-k filtering
        if config.top_k > 0:
            top_k = min(config.top_k, logits.size(-1))
            indices_to_remove = logits < torch.topk(logits, top_k)[0][..., -1, None]
            logits[indices_to_remove] = float("-inf")

        # Apply top-p (nucleus) filtering
        if config.top_p < 1.0:
            sorted_logits, sorted_indices = torch.sort(logits, descending=True)
            cumulative_probs = torch.cumsum(F.softmax(sorted_logits, dim=-1), dim=-1)
            sorted_indices_to_remove = cumulative_probs - F.softmax(sorted_logits, dim=-1) > config.top_p
            sorted_logits[sorted_indices_to_remove] = float("-inf")
            logits = torch.zeros_like(logits).scatter_(0, sorted_indices, sorted_logits)

        probs = torch.softmax(logits, dim=-1)
        return torch.multinomial(probs, num_samples=1).item()

    @staticmethod
    def batch_sample(
        logits: torch.Tensor,
        configs: List[GenerationConfig],
        generated_ids_list: List[List[int]],
    ) -> List[int]:
        """Sample next tokens for a batch of sequences."""
        import torch.nn.functional as F
        results = []
        for i, (config, gen_ids) in enumerate(zip(configs, generated_ids_list)):
            token = SamplingEngine.sample(logits[i].clone(), config, gen_ids)
            results.append(token)
        return results


# Avoid circular import
import torch.nn.functional as F
