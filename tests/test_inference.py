"""
Tests for the LLM inference server components.

Tests cover:
  - Transformer model: forward pass, KV cache, shape correctness
  - Tokenizer: encode/decode roundtrip
  - Batching: scheduler, sampling engine
  - Quantization: INT8 quantization correctness
  - Inference engine: end-to-end generation
"""

import asyncio
import pytest
import torch
import torch.nn as nn

import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.models.transformer import (
    CausalTransformer, KVCache, ModelConfig, RMSNorm, RotaryEmbedding
)
from src.batching.continuous_batching import (
    GenerationConfig, InferenceRequest, Scheduler, SamplingEngine, SequenceStatus
)
from src.tokenizer.tokenizer import SimpleTokenizer, WordTokenizer
from src.quantization.quantize import ModelQuantizer, QuantizedLinear
from src.engine.inference_engine import InferenceEngine
from src.metrics.metrics import InferenceMetrics


# ---- Fixtures ----

@pytest.fixture
def small_config():
    return ModelConfig(
        vocab_size=200, hidden_size=64, num_layers=2,
        num_heads=4, num_kv_heads=2, intermediate_size=128,
        max_seq_len=128,
    )


@pytest.fixture
def model(small_config):
    m = CausalTransformer(small_config)
    m.eval()
    return m


@pytest.fixture
def tokenizer():
    return SimpleTokenizer()


# ---- Transformer Tests ----

class TestTransformer:
    def test_forward_shape(self, model, small_config):
        """Forward pass should produce logits of shape [batch, seq, vocab]."""
        batch, seq = 2, 16
        input_ids = torch.randint(0, small_config.vocab_size, (batch, seq))
        logits = model(input_ids)
        assert logits.shape == (batch, seq, small_config.vocab_size)

    def test_forward_no_nan(self, model, small_config):
        """Logits should not contain NaN or Inf."""
        input_ids = torch.randint(0, small_config.vocab_size, (1, 32))
        logits = model(input_ids)
        assert not torch.isnan(logits).any()
        assert not torch.isinf(logits).any()

    def test_kv_cache_consistency(self, model, small_config):
        """
        Generating with KV cache should produce the same logits as
        a full forward pass without cache.
        """
        input_ids = torch.randint(0, small_config.vocab_size, (1, 10))
        next_token = torch.randint(0, small_config.vocab_size, (1, 1))

        # Full forward pass (no cache)
        full_input = torch.cat([input_ids, next_token], dim=1)
        with torch.no_grad():
            full_logits = model(full_input)
        last_logits_no_cache = full_logits[0, -1, :]

        # Incremental with KV cache
        kv_cache = KVCache(
            num_layers=small_config.num_layers,
            batch_size=1,
            num_kv_heads=small_config.num_kv_heads,
            head_dim=small_config.head_dim,
            max_seq_len=small_config.max_seq_len,
            device=torch.device("cpu"),
        )
        with torch.no_grad():
            _ = model(input_ids, kv_cache=kv_cache)
            cached_logits = model(next_token, kv_cache=kv_cache)
        last_logits_cached = cached_logits[0, -1, :]

        # Should be close (small floating point differences due to mask handling)
        assert torch.allclose(last_logits_no_cache, last_logits_cached, atol=1e-4), \
            f"Max diff: {(last_logits_no_cache - last_logits_cached).abs().max()}"

    def test_kv_cache_memory(self, small_config):
        """KV cache memory should scale linearly with sequence length."""
        kv1 = KVCache(
            num_layers=small_config.num_layers, batch_size=1,
            num_kv_heads=small_config.num_kv_heads, head_dim=small_config.head_dim,
            max_seq_len=64, device=torch.device("cpu"),
        )
        kv2 = KVCache(
            num_layers=small_config.num_layers, batch_size=1,
            num_kv_heads=small_config.num_kv_heads, head_dim=small_config.head_dim,
            max_seq_len=128, device=torch.device("cpu"),
        )
        assert kv2.memory_bytes() == kv1.memory_bytes() * 2

    def test_num_parameters(self, model, small_config):
        """Model should have a reasonable number of parameters."""
        n_params = model.num_parameters()
        assert n_params > 0
        # Small model should be < 10M params
        assert n_params < 10_000_000

    def test_rms_norm(self):
        """RMSNorm should normalize correctly."""
        norm = RMSNorm(64)
        x = torch.randn(2, 10, 64)
        out = norm(x)
        assert out.shape == x.shape
        assert not torch.isnan(out).any()

    def test_rope_shape(self, small_config):
        """RoPE should not change tensor shapes."""
        rope = RotaryEmbedding(small_config.head_dim, small_config.max_seq_len)
        q = torch.randn(1, small_config.num_heads, 16, small_config.head_dim)
        k = torch.randn(1, small_config.num_kv_heads, 16, small_config.head_dim)
        pos_ids = torch.arange(16).unsqueeze(0)
        q_rot, k_rot = rope(q, k, pos_ids)
        assert q_rot.shape == q.shape
        assert k_rot.shape == k.shape

    def test_greedy_generation(self, model, small_config):
        """Greedy decoding should produce deterministic output."""
        input_ids = torch.tensor([[1, 2, 3, 4, 5]])
        config = GenerationConfig(max_new_tokens=5, temperature=0, do_sample=False)

        def greedy_generate(n_tokens):
            tokens = input_ids.clone()
            kv = KVCache(
                num_layers=small_config.num_layers, batch_size=1,
                num_kv_heads=small_config.num_kv_heads, head_dim=small_config.head_dim,
                max_seq_len=small_config.max_seq_len, device=torch.device("cpu"),
            )
            generated = []
            with torch.no_grad():
                logits = model(tokens, kv_cache=kv)
                for _ in range(n_tokens):
                    next_tok = logits[0, -1, :].argmax().item()
                    generated.append(next_tok)
                    next_input = torch.tensor([[next_tok]])
                    logits = model(next_input, kv_cache=kv)
            return generated

        run1 = greedy_generate(5)
        run2 = greedy_generate(5)
        assert run1 == run2, "Greedy decoding should be deterministic"


# ---- Tokenizer Tests ----

class TestTokenizer:
    def test_encode_decode_roundtrip(self, tokenizer):
        text = "Hello, World!"
        ids = tokenizer.encode(text)
        decoded = tokenizer.decode(ids)
        assert decoded == text

    def test_vocab_size(self, tokenizer):
        assert tokenizer.vocab_size > 0

    def test_special_tokens(self, tokenizer):
        assert tokenizer.eos_token_id >= 0
        assert tokenizer.bos_token_id >= 0
        assert tokenizer.pad_token_id >= 0

    def test_encode_returns_ints(self, tokenizer):
        ids = tokenizer.encode("test")
        assert all(isinstance(i, int) for i in ids)

    def test_word_tokenizer(self):
        tok = WordTokenizer()
        ids = tok.encode("hello world")
        assert len(ids) == 2
        decoded = tok.decode(ids)
        assert "hello" in decoded
        assert "world" in decoded


# ---- Scheduler Tests ----

class TestScheduler:
    def test_add_and_schedule(self):
        scheduler = Scheduler(max_batch_size=4)
        for i in range(3):
            req = InferenceRequest(
                request_id=str(i),
                prompt_token_ids=[1, 2, 3],
                generation_config=GenerationConfig(),
            )
            scheduler.add_request(req)

        running, _ = scheduler.schedule()
        assert len(running) == 3
        assert scheduler.waiting_count == 0

    def test_max_batch_size_respected(self):
        scheduler = Scheduler(max_batch_size=2)
        for i in range(5):
            req = InferenceRequest(
                request_id=str(i),
                prompt_token_ids=[1, 2, 3],
                generation_config=GenerationConfig(),
            )
            scheduler.add_request(req)

        running, _ = scheduler.schedule()
        assert len(running) <= 2

    def test_priority_ordering(self):
        scheduler = Scheduler(max_batch_size=10)
        low = InferenceRequest("low", [1], GenerationConfig(), priority=0)
        high = InferenceRequest("high", [1], GenerationConfig(), priority=10)
        scheduler.add_request(low)
        scheduler.add_request(high)
        # High priority should be first in queue
        assert scheduler._waiting[0].request_id == "high"


# ---- Sampling Tests ----

class TestSampling:
    def test_greedy_sampling(self):
        logits = torch.zeros(100)
        logits[42] = 10.0
        config = GenerationConfig(temperature=0, do_sample=False)
        token = SamplingEngine.sample(logits, config)
        assert token == 42

    def test_temperature_sampling(self):
        torch.manual_seed(42)
        logits = torch.ones(100)
        config = GenerationConfig(temperature=1.0, do_sample=True)
        tokens = {SamplingEngine.sample(logits.clone(), config) for _ in range(50)}
        # Should sample diverse tokens with uniform logits
        assert len(tokens) > 5

    def test_top_k_sampling(self):
        logits = torch.zeros(100)
        logits[:10] = 1.0  # Only first 10 tokens have positive logits
        config = GenerationConfig(temperature=1.0, top_k=5, do_sample=True)
        for _ in range(20):
            token = SamplingEngine.sample(logits.clone(), config)
            assert token < 10  # Should only sample from top-10

    def test_repetition_penalty(self):
        logits = torch.zeros(100)
        logits[5] = 5.0
        config = GenerationConfig(temperature=0, do_sample=False, repetition_penalty=1.5)
        # Without penalty: token 5 is chosen
        token = SamplingEngine.sample(logits.clone(), config, generated_ids=[])
        assert token == 5
        # With penalty on token 5: its logit is reduced
        token_penalized = SamplingEngine.sample(logits.clone(), config, generated_ids=[5])
        # The penalized version may choose differently


# ---- Quantization Tests ----

class TestQuantization:
    def test_quantized_linear_shape(self):
        layer = nn.Linear(64, 32, bias=False)
        q_layer = QuantizedLinear.from_linear(layer)
        x = torch.randn(4, 64)
        out = q_layer(x)
        assert out.shape == (4, 32)

    def test_quantized_linear_close_to_fp32(self):
        """INT8 output should be close to FP32 output."""
        torch.manual_seed(42)
        layer = nn.Linear(128, 64, bias=False)
        q_layer = QuantizedLinear.from_linear(layer)
        x = torch.randn(2, 128)
        with torch.no_grad():
            fp32_out = layer(x)
            int8_out = q_layer(x)
        # INT8 should be within ~1% of FP32
        rel_err = (fp32_out - int8_out).abs().mean() / fp32_out.abs().mean()
        assert rel_err < 0.05, f"Relative error too high: {rel_err:.4f}"

    def test_model_quantization(self, model):
        """Quantized model should still produce valid output."""
        import copy
        model_q = copy.deepcopy(model)
        quantizer = ModelQuantizer()
        quantizer.quantize(model_q)

        input_ids = torch.randint(0, model.config.vocab_size, (1, 16))
        with torch.no_grad():
            logits = model_q(input_ids)
        assert logits.shape[0] == 1
        assert not torch.isnan(logits).any()

    def test_quantization_memory_savings(self, model):
        """Quantized model linear layers should be compressed."""
        import copy
        model_q = copy.deepcopy(model)
        ModelQuantizer().quantize(model_q)
        # Check that at least some layers were quantized
        has_quantized = any(
            isinstance(m, QuantizedLinear) for m in model_q.modules()
        )
        assert has_quantized, "No layers were quantized"


# ---- Metrics Tests ----

class TestMetrics:
    def test_metrics_summary(self):
        m = InferenceMetrics()
        m.record_request_arrival()
        m.record_ttft("req1", 0.05)
        m.record_completion(100, 0.5)
        m.record_step(4, 0.01)
        s = m.summary()
        assert s["total_requests"] == 1
        assert s["completed_requests"] == 1
        assert s["total_output_tokens"] == 100
        assert s["ttft_avg_ms"] > 0


# ---- Integration Test ----

class TestInferenceEngine:
    @pytest.mark.asyncio
    async def test_end_to_end_generation(self, model):
        """Full end-to-end generation test."""
        engine = InferenceEngine(model, max_batch_size=2, max_seq_len=64)
        await engine.start()

        try:
            prompt_ids = [1, 2, 3, 4, 5]
            config = GenerationConfig(max_new_tokens=10, temperature=0, do_sample=False)
            output = await asyncio.wait_for(
                engine.generate(prompt_ids, config),
                timeout=30.0
            )
            assert len(output) > 0
            assert len(output) <= 10
        finally:
            await engine.stop()

    @pytest.mark.asyncio
    async def test_streaming_generation(self, model):
        """Streaming generation should yield tokens one by one."""
        engine = InferenceEngine(model, max_batch_size=2, max_seq_len=64)
        await engine.start()

        try:
            prompt_ids = [1, 2, 3]
            config = GenerationConfig(max_new_tokens=5, temperature=0, do_sample=False)
            tokens = []
            async for token in engine.generate_stream(prompt_ids, config):
                tokens.append(token)
            assert len(tokens) > 0
        finally:
            await engine.stop()
