"""
Benchmarking script for the LLM inference server.

Measures:
  - Throughput (tokens/sec) vs batch size
  - Latency (TTFT, E2E) vs sequence length
  - KV cache memory usage vs sequence length
  - Quantization speedup and memory savings

Usage:
    python3 benchmarks/benchmark.py
    python3 benchmarks/benchmark.py --model small --batch-sizes 1 2 4 8
"""

from __future__ import annotations

import argparse
import asyncio
import time
from typing import List

import torch

import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.models.transformer import CausalTransformer, KVCache, ModelConfig
from src.batching.continuous_batching import GenerationConfig, SamplingEngine
from src.quantization.quantize import ModelQuantizer


def benchmark_forward_pass(
    model: CausalTransformer,
    batch_size: int,
    seq_len: int,
    num_runs: int = 20,
    device: torch.device = torch.device("cpu"),
) -> dict:
    """Benchmark a single forward pass (prefill phase)."""
    model.eval()
    input_ids = torch.randint(0, model.config.vocab_size, (batch_size, seq_len), device=device)

    # Warmup
    with torch.no_grad():
        for _ in range(3):
            _ = model(input_ids)

    # Benchmark
    times = []
    with torch.no_grad():
        for _ in range(num_runs):
            start = time.perf_counter()
            _ = model(input_ids)
            times.append(time.perf_counter() - start)

    avg_ms = sum(times) / len(times) * 1000
    tokens_per_sec = (batch_size * seq_len) / (avg_ms / 1000)

    return {
        "batch_size": batch_size,
        "seq_len": seq_len,
        "avg_latency_ms": round(avg_ms, 2),
        "tokens_per_sec": round(tokens_per_sec, 0),
        "p50_ms": round(sorted(times)[len(times) // 2] * 1000, 2),
        "p99_ms": round(sorted(times)[int(len(times) * 0.99)] * 1000, 2),
    }


def benchmark_decode_step(
    model: CausalTransformer,
    batch_size: int,
    past_seq_len: int,
    num_runs: int = 50,
    device: torch.device = torch.device("cpu"),
) -> dict:
    """Benchmark a single decode step (with KV cache)."""
    model.eval()

    # Create KV cache with past context
    kv_cache = KVCache(
        num_layers=model.config.num_layers,
        batch_size=batch_size,
        num_kv_heads=model.config.num_kv_heads,
        head_dim=model.config.head_dim,
        max_seq_len=model.config.max_seq_len,
        device=device,
    )

    # Fill cache with past context
    past_ids = torch.randint(0, model.config.vocab_size, (batch_size, past_seq_len), device=device)
    with torch.no_grad():
        _ = model(past_ids, kv_cache=kv_cache)

    # Benchmark single-token decode
    next_token = torch.randint(0, model.config.vocab_size, (batch_size, 1), device=device)
    times = []
    with torch.no_grad():
        for _ in range(num_runs):
            # Reset to past_seq_len for each run
            kv_cache._seq_len = past_seq_len
            start = time.perf_counter()
            _ = model(next_token, kv_cache=kv_cache)
            times.append(time.perf_counter() - start)

    avg_ms = sum(times) / len(times) * 1000
    tokens_per_sec = batch_size / (avg_ms / 1000)

    return {
        "batch_size": batch_size,
        "past_seq_len": past_seq_len,
        "avg_decode_ms": round(avg_ms, 2),
        "decode_tokens_per_sec": round(tokens_per_sec, 0),
    }


def benchmark_kv_cache_memory(model: CausalTransformer) -> None:
    """Show KV cache memory usage at different sequence lengths."""
    print("\n=== KV Cache Memory Usage ===")
    print(f"{'Seq Len':>10} {'Batch':>8} {'KV Cache MB':>14}")
    print("-" * 35)
    for seq_len in [128, 256, 512, 1024, 2048]:
        for batch_size in [1, 4]:
            kv = KVCache(
                num_layers=model.config.num_layers,
                batch_size=batch_size,
                num_kv_heads=model.config.num_kv_heads,
                head_dim=model.config.head_dim,
                max_seq_len=seq_len,
                device=torch.device("cpu"),
            )
            mb = kv.memory_bytes() / (1024 * 1024)
            print(f"{seq_len:>10} {batch_size:>8} {mb:>13.2f}")


def benchmark_quantization(model: CausalTransformer) -> None:
    """Compare FP32 vs INT8 quantized model."""
    print("\n=== Quantization Benchmark ===")

    # FP32 baseline
    fp32_params = sum(p.numel() for p in model.parameters())
    fp32_mb = fp32_params * 4 / (1024 * 1024)

    # Quantize
    import copy
    model_q = copy.deepcopy(model)
    quantizer = ModelQuantizer()
    quantizer.quantize(model_q)
    stats = ModelQuantizer.memory_stats(model_q)

    print(f"FP32 model size:      {fp32_mb:.1f} MB ({fp32_params:,} params)")
    print(f"INT8 model size:      {stats['quantized_mb']:.1f} MB")
    print(f"Compression ratio:    {stats['compression_ratio']:.2f}x")

    # Speed comparison
    input_ids = torch.randint(0, model.config.vocab_size, (1, 64))
    runs = 20

    with torch.no_grad():
        t0 = time.perf_counter()
        for _ in range(runs):
            model(input_ids)
        fp32_ms = (time.perf_counter() - t0) / runs * 1000

        t0 = time.perf_counter()
        for _ in range(runs):
            model_q(input_ids)
        int8_ms = (time.perf_counter() - t0) / runs * 1000

    print(f"FP32 latency:         {fp32_ms:.2f} ms")
    print(f"INT8 latency:         {int8_ms:.2f} ms")
    print(f"Speedup:              {fp32_ms / int8_ms:.2f}x")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--batch-sizes", nargs="+", type=int, default=[1, 2, 4, 8])
    parser.add_argument("--seq-lens", nargs="+", type=int, default=[32, 64, 128, 256])
    args = parser.parse_args()

    print("=" * 60)
    print("  LLM Inference Server — Performance Benchmark")
    print("=" * 60)

    model = CausalTransformer.small()
    model.eval()
    device = torch.device("cpu")

    print(f"\nModel: {model.num_parameters():,} parameters")
    print(f"Config: {model.config.num_layers} layers, "
          f"{model.config.num_heads} heads, "
          f"hidden={model.config.hidden_size}")

    # Prefill benchmark
    print("\n=== Prefill Phase (Forward Pass) ===")
    print(f"{'Batch':>6} {'SeqLen':>8} {'Latency ms':>12} {'Tokens/sec':>12}")
    print("-" * 42)
    for batch_size in args.batch_sizes:
        for seq_len in args.seq_lens:
            result = benchmark_forward_pass(model, batch_size, seq_len, device=device)
            print(f"{batch_size:>6} {seq_len:>8} {result['avg_latency_ms']:>12.2f} {result['tokens_per_sec']:>12.0f}")

    # Decode benchmark
    print("\n=== Decode Phase (Single Token with KV Cache) ===")
    print(f"{'Batch':>6} {'PastLen':>8} {'Decode ms':>11} {'Tok/sec':>10}")
    print("-" * 38)
    for batch_size in [1, 4]:
        for past_len in [32, 64, 128]:
            result = benchmark_decode_step(model, batch_size, past_len, device=device)
            print(f"{batch_size:>6} {past_len:>8} {result['avg_decode_ms']:>11.2f} {result['decode_tokens_per_sec']:>10.0f}")

    benchmark_kv_cache_memory(model)
    benchmark_quantization(model)

    print("\nBenchmark complete.")


if __name__ == "__main__":
    main()
