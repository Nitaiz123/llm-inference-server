"""
FastAPI HTTP server for the LLM inference engine.

Exposes an OpenAI-compatible API:
  POST /v1/completions           — text completion
  POST /v1/chat/completions      — chat completion (streaming supported)
  GET  /v1/models                — list available models
  GET  /health                   — health check
  GET  /metrics                  — Prometheus-style metrics
  GET  /stats                    — engine statistics

Streaming uses Server-Sent Events (SSE), compatible with the OpenAI SDK.
"""

from __future__ import annotations

import asyncio
import json
import time
import uuid
from contextlib import asynccontextmanager
from typing import AsyncIterator, List, Optional

from fastapi import FastAPI, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, StreamingResponse
from pydantic import BaseModel, Field

from ..batching.continuous_batching import GenerationConfig
from ..engine.inference_engine import InferenceEngine
from ..models.transformer import CausalTransformer, ModelConfig
from ..tokenizer.tokenizer import SimpleTokenizer


# ---- Pydantic Models ----

class CompletionRequest(BaseModel):
    model: str = "llm-inference-server"
    prompt: str
    max_tokens: int = Field(default=256, ge=1, le=4096)
    temperature: float = Field(default=1.0, ge=0.0, le=2.0)
    top_p: float = Field(default=1.0, ge=0.0, le=1.0)
    top_k: int = Field(default=0, ge=0)
    repetition_penalty: float = Field(default=1.0, ge=0.5, le=2.0)
    stream: bool = False
    stop: Optional[List[str]] = None


class ChatMessage(BaseModel):
    role: str  # "system", "user", "assistant"
    content: str


class ChatCompletionRequest(BaseModel):
    model: str = "llm-inference-server"
    messages: List[ChatMessage]
    max_tokens: int = Field(default=256, ge=1, le=4096)
    temperature: float = Field(default=1.0, ge=0.0, le=2.0)
    top_p: float = Field(default=1.0, ge=0.0, le=1.0)
    stream: bool = False


# ---- Global State ----

_engine: Optional[InferenceEngine] = None
_tokenizer: Optional[SimpleTokenizer] = None


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Initialize and teardown the inference engine."""
    global _engine, _tokenizer

    # Load model (small model for demo; in production, load from checkpoint)
    config = ModelConfig(
        vocab_size=131,   # SimpleTokenizer vocab size
        hidden_size=128,
        num_layers=2,
        num_heads=4,
        num_kv_heads=2,
        intermediate_size=256,
        max_seq_len=512,
    )
    model = CausalTransformer(config)
    _tokenizer = SimpleTokenizer()

    _engine = InferenceEngine(
        model=model,
        max_batch_size=8,
        max_seq_len=512,
    )
    await _engine.start()
    print(f"[Server] Engine started. Model params: {model.num_parameters():,}")

    yield

    await _engine.stop()
    print("[Server] Engine stopped.")


# ---- FastAPI App ----

app = FastAPI(
    title="LLM Inference Server",
    description="Production-grade LLM inference with continuous batching and KV cache",
    version="1.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


# ---- Endpoints ----

@app.get("/health")
async def health():
    return {"status": "ok", "timestamp": time.time()}


@app.get("/stats")
async def stats():
    if _engine is None:
        raise HTTPException(503, "Engine not initialized")
    return _engine.stats()


@app.get("/metrics")
async def metrics():
    """Prometheus-compatible metrics endpoint."""
    if _engine is None:
        raise HTTPException(503, "Engine not initialized")
    s = _engine.stats()
    m = s["metrics"]
    lines = [
        f'# HELP llm_requests_total Total inference requests',
        f'llm_requests_total {m["total_requests"]}',
        f'# HELP llm_tokens_total Total output tokens generated',
        f'llm_tokens_total {m["total_output_tokens"]}',
        f'# HELP llm_ttft_avg_ms Average time to first token (ms)',
        f'llm_ttft_avg_ms {m["ttft_avg_ms"]}',
        f'# HELP llm_latency_p99_ms P99 end-to-end latency (ms)',
        f'llm_latency_p99_ms {m["latency_p99_ms"]}',
        f'# HELP llm_queue_depth Current waiting queue depth',
        f'llm_queue_depth {s["scheduler"]["waiting"]}',
    ]
    return StreamingResponse(
        iter(["\n".join(lines) + "\n"]),
        media_type="text/plain; version=0.0.4"
    )


@app.get("/v1/models")
async def list_models():
    return {
        "object": "list",
        "data": [{
            "id": "llm-inference-server",
            "object": "model",
            "created": int(time.time()),
            "owned_by": "local",
        }]
    }


@app.post("/v1/completions")
async def completions(request: CompletionRequest):
    if _engine is None or _tokenizer is None:
        raise HTTPException(503, "Engine not initialized")

    prompt_ids = _tokenizer.encode(request.prompt)
    gen_config = GenerationConfig(
        max_new_tokens=request.max_tokens,
        temperature=request.temperature,
        top_p=request.top_p,
        top_k=request.top_k,
        repetition_penalty=request.repetition_penalty,
        eos_token_id=_tokenizer.eos_token_id,
        do_sample=request.temperature > 0,
    )

    if request.stream:
        return StreamingResponse(
            _stream_completion(prompt_ids, gen_config, request.model),
            media_type="text/event-stream",
        )

    output_ids = await _engine.generate(prompt_ids, gen_config)
    output_text = _tokenizer.decode(output_ids)

    return {
        "id": f"cmpl-{uuid.uuid4().hex[:8]}",
        "object": "text_completion",
        "created": int(time.time()),
        "model": request.model,
        "choices": [{
            "text": output_text,
            "index": 0,
            "finish_reason": "stop",
        }],
        "usage": {
            "prompt_tokens": len(prompt_ids),
            "completion_tokens": len(output_ids),
            "total_tokens": len(prompt_ids) + len(output_ids),
        }
    }


@app.post("/v1/chat/completions")
async def chat_completions(request: ChatCompletionRequest):
    if _engine is None or _tokenizer is None:
        raise HTTPException(503, "Engine not initialized")

    # Format chat messages into a single prompt
    prompt = _format_chat_prompt(request.messages)
    prompt_ids = _tokenizer.encode(prompt)

    gen_config = GenerationConfig(
        max_new_tokens=request.max_tokens,
        temperature=request.temperature,
        top_p=request.top_p,
        eos_token_id=_tokenizer.eos_token_id,
        do_sample=request.temperature > 0,
    )

    if request.stream:
        return StreamingResponse(
            _stream_chat_completion(prompt_ids, gen_config, request.model),
            media_type="text/event-stream",
        )

    output_ids = await _engine.generate(prompt_ids, gen_config)
    output_text = _tokenizer.decode(output_ids)

    return {
        "id": f"chatcmpl-{uuid.uuid4().hex[:8]}",
        "object": "chat.completion",
        "created": int(time.time()),
        "model": request.model,
        "choices": [{
            "index": 0,
            "message": {"role": "assistant", "content": output_text},
            "finish_reason": "stop",
        }],
        "usage": {
            "prompt_tokens": len(prompt_ids),
            "completion_tokens": len(output_ids),
            "total_tokens": len(prompt_ids) + len(output_ids),
        }
    }


# ---- Helpers ----

def _format_chat_prompt(messages: List[ChatMessage]) -> str:
    """Format chat messages into a single prompt string (LLaMA-style)."""
    parts = []
    for msg in messages:
        if msg.role == "system":
            parts.append(f"[SYSTEM] {msg.content}")
        elif msg.role == "user":
            parts.append(f"[USER] {msg.content}")
        elif msg.role == "assistant":
            parts.append(f"[ASSISTANT] {msg.content}")
    parts.append("[ASSISTANT]")
    return "\n".join(parts)


async def _stream_completion(
    prompt_ids: list, gen_config: GenerationConfig, model_id: str
) -> AsyncIterator[str]:
    """Stream completion tokens as SSE events."""
    completion_id = f"cmpl-{uuid.uuid4().hex[:8]}"
    async for token_id in _engine.generate_stream(prompt_ids, gen_config):
        token_text = _tokenizer.decode([token_id])
        chunk = {
            "id": completion_id,
            "object": "text_completion",
            "created": int(time.time()),
            "model": model_id,
            "choices": [{"text": token_text, "index": 0, "finish_reason": None}],
        }
        yield f"data: {json.dumps(chunk)}\n\n"
    yield "data: [DONE]\n\n"


async def _stream_chat_completion(
    prompt_ids: list, gen_config: GenerationConfig, model_id: str
) -> AsyncIterator[str]:
    """Stream chat completion tokens as SSE events."""
    completion_id = f"chatcmpl-{uuid.uuid4().hex[:8]}"
    async for token_id in _engine.generate_stream(prompt_ids, gen_config):
        token_text = _tokenizer.decode([token_id])
        chunk = {
            "id": completion_id,
            "object": "chat.completion.chunk",
            "created": int(time.time()),
            "model": model_id,
            "choices": [{
                "index": 0,
                "delta": {"content": token_text},
                "finish_reason": None,
            }],
        }
        yield f"data: {json.dumps(chunk)}\n\n"
    yield "data: [DONE]\n\n"
