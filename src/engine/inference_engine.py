"""
Inference Engine — the core serving loop.

The engine orchestrates:
  1. Request intake and scheduling
  2. Prefill phase: process the full prompt in one forward pass
  3. Decode phase: autoregressively generate tokens one step at a time
  4. Continuous batching: dynamically add/remove sequences each step
  5. Streaming: yield tokens as they are generated

This is the same architecture used by vLLM, TGI (Text Generation Inference),
and NVIDIA TensorRT-LLM.
"""

from __future__ import annotations

import asyncio
import time
import uuid
from typing import AsyncIterator, Dict, List, Optional

import torch
import torch.nn as nn

from ..batching.continuous_batching import (
    GenerationConfig, InferenceRequest, KVCacheBlock,
    Scheduler, SamplingEngine, SequenceStatus,
)
from ..models.transformer import CausalTransformer, KVCache, ModelConfig
from ..metrics.metrics import InferenceMetrics


class InferenceEngine:
    """
    Production-grade LLM inference engine with continuous batching.

    Features:
      - Continuous batching (in-flight batching)
      - Per-sequence KV cache management
      - Prefill + decode phase separation
      - Async request handling with streaming
      - Metrics collection (throughput, latency, TTFT)
      - Graceful shutdown
    """

    def __init__(
        self,
        model: CausalTransformer,
        max_batch_size: int = 8,
        max_seq_len: int = 2048,
        max_tokens_per_batch: int = 4096,
        device: Optional[torch.device] = None,
    ):
        self.model = model
        self.config = model.config
        self.max_batch_size = max_batch_size
        self.max_seq_len = max_seq_len
        self.device = device or torch.device("cpu")

        self.model.to(self.device)
        self.model.eval()

        self.scheduler = Scheduler(max_batch_size, max_tokens_per_batch)
        self.metrics = InferenceMetrics()

        # Per-request KV cache blocks
        self._kv_caches: Dict[str, KVCache] = {}

        # Background decode loop task
        self._decode_task: Optional[asyncio.Task] = None
        self._running = False

        # Pending result futures: request_id -> Future
        self._result_futures: Dict[str, asyncio.Future] = {}
        self._stream_queues: Dict[str, asyncio.Queue] = {}

    async def start(self) -> None:
        """Start the background decode loop."""
        self._running = True
        loop = asyncio.get_event_loop()
        self._decode_task = loop.create_task(self._decode_loop())

    async def stop(self) -> None:
        """Gracefully stop the engine."""
        self._running = False
        if self._decode_task:
            self._decode_task.cancel()
            try:
                await self._decode_task
            except asyncio.CancelledError:
                pass

    async def generate(
        self,
        prompt_token_ids: List[int],
        generation_config: Optional[GenerationConfig] = None,
        priority: int = 0,
    ) -> List[int]:
        """
        Generate tokens for a prompt (non-streaming).

        Returns the full list of generated token IDs.
        """
        if generation_config is None:
            generation_config = GenerationConfig()

        request_id = str(uuid.uuid4())
        request = InferenceRequest(
            request_id=request_id,
            prompt_token_ids=prompt_token_ids,
            generation_config=generation_config,
            priority=priority,
        )

        loop = asyncio.get_event_loop()
        future = loop.create_future()
        self._result_futures[request_id] = future

        self.scheduler.add_request(request)
        self.metrics.record_request_arrival()

        result = await future
        return result

    async def generate_stream(
        self,
        prompt_token_ids: List[int],
        generation_config: Optional[GenerationConfig] = None,
        priority: int = 0,
    ) -> AsyncIterator[int]:
        """
        Generate tokens with streaming (yields each token as it's produced).
        """
        if generation_config is None:
            generation_config = GenerationConfig()

        request_id = str(uuid.uuid4())
        request = InferenceRequest(
            request_id=request_id,
            prompt_token_ids=prompt_token_ids,
            generation_config=generation_config,
            priority=priority,
        )

        queue: asyncio.Queue = asyncio.Queue()
        self._stream_queues[request_id] = queue

        self.scheduler.add_request(request)
        self.metrics.record_request_arrival()

        while True:
            token = await queue.get()
            if token is None:  # Sentinel: generation finished
                break
            yield token

        del self._stream_queues[request_id]

    async def _decode_loop(self) -> None:
        """
        Main continuous batching decode loop.

        Each iteration:
          1. Schedule: determine which requests to run
          2. Prefill: process prompts for newly admitted requests
          3. Decode: generate one token for all running requests
          4. Update: append tokens, check for completion
        """
        while self._running:
            running, _ = self.scheduler.schedule()

            if not running:
                await asyncio.sleep(0.001)  # Yield control when idle
                continue

            step_start = time.perf_counter()

            # Separate prefill (new) from decode (ongoing) sequences
            prefill_seqs = [r for r in running if r.output_len == 0]
            decode_seqs = [r for r in running if r.output_len > 0]

            # --- Prefill Phase ---
            for req in prefill_seqs:
                await self._prefill(req)

            # --- Decode Phase ---
            if decode_seqs:
                await self._decode_step(decode_seqs)

            step_time = time.perf_counter() - step_start
            self.metrics.record_step(len(running), step_time)

            # Yield control to allow new requests to arrive
            await asyncio.sleep(0)

    async def _prefill(self, request: InferenceRequest) -> None:
        """
        Prefill phase: process the full prompt and generate the first token.
        """
        prompt_ids = request.prompt_token_ids
        input_ids = torch.tensor([prompt_ids], dtype=torch.long, device=self.device)

        # Allocate KV cache for this sequence
        kv_cache = KVCache(
            num_layers=self.config.num_layers,
            batch_size=1,
            num_kv_heads=self.config.num_kv_heads,
            head_dim=self.config.head_dim,
            max_seq_len=self.max_seq_len,
            device=self.device,
        )
        self._kv_caches[request.request_id] = kv_cache

        with torch.no_grad():
            logits = self.model(input_ids, kv_cache=kv_cache)

        # Sample the first output token from the last position
        next_token = SamplingEngine.sample(
            logits[0, -1, :].clone(),
            request.generation_config,
            request.prompt_token_ids,
        )

        request.output_token_ids.append(next_token)
        self.metrics.record_ttft(request.request_id, time.time() - request.arrival_time)

        # Stream the first token
        if request.request_id in self._stream_queues:
            await self._stream_queues[request.request_id].put(next_token)

        # Check for immediate completion
        self._check_completion(request)

    async def _decode_step(self, requests: List[InferenceRequest]) -> None:
        """
        Decode phase: generate one token for each active sequence.

        In a production system, all sequences would be batched into a single
        forward pass. Here we process them sequentially for clarity.
        """
        for request in requests:
            if request.is_finished():
                continue

            kv_cache = self._kv_caches.get(request.request_id)
            if kv_cache is None:
                continue

            # Feed only the last generated token
            last_token = request.output_token_ids[-1]
            input_ids = torch.tensor([[last_token]], dtype=torch.long, device=self.device)

            with torch.no_grad():
                logits = self.model(input_ids, kv_cache=kv_cache)

            next_token = SamplingEngine.sample(
                logits[0, -1, :].clone(),
                request.generation_config,
                request.prompt_token_ids + request.output_token_ids,
            )

            request.output_token_ids.append(next_token)

            # Stream the token
            if request.request_id in self._stream_queues:
                await self._stream_queues[request.request_id].put(next_token)

            self._check_completion(request)

    def _check_completion(self, request: InferenceRequest) -> None:
        """Check if a request has finished generating."""
        config = request.generation_config
        last_token = request.output_token_ids[-1]

        finished = (
            last_token == config.eos_token_id
            or request.output_len >= config.max_new_tokens
            or request.total_len >= self.max_seq_len
        )

        if finished:
            request.status = SequenceStatus.FINISHED
            request.finish_time = time.time()

            # Clean up KV cache
            if request.request_id in self._kv_caches:
                del self._kv_caches[request.request_id]

            # Resolve the future
            if request.request_id in self._result_futures:
                future = self._result_futures.pop(request.request_id)
                if not future.done():
                    future.set_result(request.output_token_ids)

            # Send stream sentinel
            if request.request_id in self._stream_queues:
                asyncio.get_event_loop().create_task(
                    self._stream_queues[request.request_id].put(None)
                )

            self.metrics.record_completion(
                request.output_len,
                request.finish_time - request.arrival_time,
            )

    def stats(self) -> dict:
        return {
            "scheduler": self.scheduler.stats(),
            "metrics": self.metrics.summary(),
            "kv_caches_active": len(self._kv_caches),
        }
