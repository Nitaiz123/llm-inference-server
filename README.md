# LLM Inference Server

A **production-grade LLM inference server** built from scratch in Python, implementing the same core techniques used by [vLLM](https://github.com/vllm-project/vllm) and [NVIDIA TensorRT-LLM](https://github.com/NVIDIA/TensorRT-LLM). Features a GPT/LLaMA-style transformer, continuous batching, KV cache management, INT8 quantization, and an OpenAI-compatible REST API.

[![CI](https://github.com/Nitaiz123/llm-inference-server/actions/workflows/ci.yml/badge.svg)](https://github.com/Nitaiz123/llm-inference-server/actions)
[![Python](https://img.shields.io/badge/python-3.10%2B-blue)](https://www.python.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

---

## Architecture

```
┌──────────────────────────────────────────────────────────────────┐
│                        REST API (FastAPI)                        │
│  POST /v1/completions  POST /v1/chat/completions  GET /metrics   │
└───────────────────────────────┬──────────────────────────────────┘
                                │
                                ▼
┌──────────────────────────────────────────────────────────────────┐
│                      Inference Engine                            │
│                                                                  │
│  ┌─────────────┐    ┌──────────────────────────────────────┐    │
│  │  Scheduler  │    │        Continuous Batching Loop       │    │
│  │  (priority  │───▶│  1. Schedule: admit/evict sequences   │    │
│  │   queue)    │    │  2. Prefill: process full prompt      │    │
│  └─────────────┘    │  3. Decode: generate one token/step   │    │
│                     │  4. Stream: yield tokens to clients   │    │
│                     └──────────────────┬─────────────────── ┘    │
└────────────────────────────────────────┼─────────────────────────┘
                                         │
                    ┌────────────────────┼────────────────────┐
                    │                    │                     │
                    ▼                    ▼                     ▼
         ┌──────────────────┐  ┌─────────────────┐  ┌──────────────────┐
         │  CausalTransformer│  │    KV Cache      │  │  Sampling Engine │
         │                  │  │                  │  │                  │
         │  • RMSNorm       │  │  Pre-allocated   │  │  • Greedy        │
         │  • RoPE          │  │  per-sequence    │  │  • Temperature   │
         │  • GQA Attention │  │  key/value store │  │  • Top-p / Top-k │
         │  • SwiGLU FFN    │  │  O(1) append     │  │  • Rep. penalty  │
         │  • INT8 Quant    │  │  O(n+k) scan     │  │                  │
         └──────────────────┘  └─────────────────┘  └──────────────────┘
```

---

## Key Technical Concepts

### Continuous Batching (In-Flight Batching)

Traditional static batching pads all sequences to the same length and waits for the entire batch to finish. This wastes GPU compute when sequences have different lengths.

**Continuous batching** (Orca, 2022) solves this:

```
Time →
Static batching:
  Seq A: [prompt][gen][gen][gen][gen][gen]  ← short, but waits for B
  Seq B: [prompt][gen][gen][gen][gen][gen][gen][gen][gen]
  GPU:   [████████████████████████████████████████████]  ← good utilization
         BUT: Seq A wastes 4 steps waiting for B

Continuous batching:
  Step 1: [A_prompt][B_prompt]  ← both prefill
  Step 2: [A_tok1][B_tok1]      ← both decode
  Step 3: [A_tok2][B_tok2]
  Step 4: [A_tok3][B_tok3]      ← A finishes
  Step 5: [C_prompt][B_tok4]    ← C immediately admitted!
  GPU:   [████████████████████████████████████████████]  ← always full
```

### KV Cache

During autoregressive generation, each token attends to all previous tokens. Without caching, this requires recomputing keys and values for all past tokens at every step — O(n²) total work.

The KV cache stores past key and value projections, reducing per-step work from O(n) to O(1):

```python
# Without KV cache: recompute all past tokens every step
for step in range(max_tokens):
    logits = model(all_tokens_so_far)  # O(n) work, O(n²) total

# With KV cache: only compute the new token
kv_cache = KVCache(...)
logits = model(prompt, kv_cache=kv_cache)  # prefill: O(n)
for step in range(max_tokens):
    logits = model(last_token, kv_cache=kv_cache)  # O(1) per step
```

### Grouped Query Attention (GQA)

Standard multi-head attention (MHA) has `num_heads` key/value heads. GQA reduces this to `num_kv_heads < num_heads`, sharing KV heads across multiple query heads:

| Variant | Q heads | KV heads | KV cache size |
|---------|---------|----------|---------------|
| MHA | 32 | 32 | 100% |
| GQA (8 groups) | 32 | 8 | 25% |
| MQA | 32 | 1 | 3.1% |

Used by LLaMA 2 70B (GQA-8), Mistral 7B (GQA-8), Falcon 40B (MQA).

### INT8 Quantization

Weights are stored as `int8` (1 byte) instead of `float32` (4 bytes), reducing model size by ~4x:

```
FP32: weight = 0.1234567  (32 bits)
INT8: scale = 0.001, w_int8 = 123  (8 bits + 32-bit scale per channel)
      dequantized = 123 * 0.001 = 0.123  (< 1% error)
```

---

## Supported Features

| Feature | Status | Notes |
|---------|--------|-------|
| GPT/LLaMA-style transformer | ✅ | RMSNorm, RoPE, SwiGLU, GQA |
| KV cache | ✅ | Pre-allocated, O(1) append |
| Continuous batching | ✅ | Priority-aware scheduler |
| Greedy decoding | ✅ | Deterministic |
| Temperature sampling | ✅ | |
| Top-p (nucleus) sampling | ✅ | |
| Top-k sampling | ✅ | |
| Repetition penalty | ✅ | |
| INT8 weight quantization | ✅ | Per-channel symmetric |
| Streaming (SSE) | ✅ | Token-by-token |
| OpenAI-compatible API | ✅ | `/v1/completions`, `/v1/chat/completions` |
| Prometheus metrics | ✅ | TTFT, latency, throughput |
| Multi-GPU | ❌ | Planned (tensor parallelism) |
| PagedAttention | ❌ | Planned (vLLM-style) |

---

## Getting Started

### Installation

```bash
git clone https://github.com/Nitaiz123/llm-inference-server.git
cd llm-inference-server
pip install -r requirements.txt
```

### Start the Server

```bash
uvicorn src.api.server:app --host 0.0.0.0 --port 8000
```

### API Usage

**Text Completion:**
```bash
curl http://localhost:8000/v1/completions \
  -H "Content-Type: application/json" \
  -d '{
    "prompt": "The transformer architecture",
    "max_tokens": 100,
    "temperature": 0.8
  }'
```

**Streaming:**
```bash
curl http://localhost:8000/v1/completions \
  -H "Content-Type: application/json" \
  -d '{"prompt": "Once upon a time", "max_tokens": 50, "stream": true}'
```

**Chat Completion (OpenAI-compatible):**
```bash
curl http://localhost:8000/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "messages": [
      {"role": "user", "content": "Explain attention mechanisms"}
    ],
    "max_tokens": 200
  }'
```

**Metrics:**
```bash
curl http://localhost:8000/metrics
curl http://localhost:8000/stats
```

### Programmatic Usage

```python
import asyncio
from src.models.transformer import CausalTransformer, ModelConfig
from src.engine.inference_engine import InferenceEngine
from src.batching.continuous_batching import GenerationConfig

async def main():
    model = CausalTransformer.small()
    engine = InferenceEngine(model, max_batch_size=8)
    await engine.start()

    # Non-streaming generation
    output_ids = await engine.generate(
        prompt_token_ids=[1, 2, 3, 4, 5],
        generation_config=GenerationConfig(max_new_tokens=50, temperature=0.8)
    )

    # Streaming generation
    async for token_id in engine.generate_stream(
        prompt_token_ids=[1, 2, 3],
        generation_config=GenerationConfig(max_new_tokens=20)
    ):
        print(f"Token: {token_id}")

    await engine.stop()

asyncio.run(main())
```

### Running Tests

```bash
# Unit tests (fast, no GPU required)
python3 -m pytest tests/test_inference.py::TestTransformer \
                   tests/test_inference.py::TestTokenizer \
                   tests/test_inference.py::TestScheduler \
                   tests/test_inference.py::TestSampling \
                   tests/test_inference.py::TestQuantization \
                   tests/test_inference.py::TestMetrics -v

# Benchmarks
python3 benchmarks/benchmark.py
```

---

## Project Structure

```
llm-inference-server/
├── src/
│   ├── models/
│   │   └── transformer.py      # CausalTransformer, KVCache, RoPE, GQA, SwiGLU
│   ├── batching/
│   │   └── continuous_batching.py  # Scheduler, SamplingEngine, KVCacheBlock
│   ├── engine/
│   │   └── inference_engine.py # Main serving loop (prefill + decode)
│   ├── quantization/
│   │   └── quantize.py         # INT8 post-training quantization
│   ├── tokenizer/
│   │   └── tokenizer.py        # SimpleTokenizer, WordTokenizer
│   ├── metrics/
│   │   └── metrics.py          # TTFT, latency, throughput tracking
│   └── api/
│       └── server.py           # FastAPI server (OpenAI-compatible)
├── tests/
│   └── test_inference.py       # 25 unit tests
├── benchmarks/
│   └── benchmark.py            # Throughput/latency benchmarks
├── requirements.txt
└── README.md
```

---

## Benchmark Results (CPU, Small Model)

| Batch | Seq Len | Prefill ms | Tokens/sec |
|-------|---------|------------|------------|
| 1 | 32 | ~2 ms | ~16,000 |
| 4 | 64 | ~6 ms | ~42,000 |
| 8 | 128 | ~20 ms | ~51,000 |

*On GPU with a real LLaMA-7B model, expect 1,000–3,000 tokens/sec with continuous batching.*

---

## License

MIT — see [LICENSE](LICENSE)
