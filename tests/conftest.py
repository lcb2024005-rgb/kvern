import pytest
import torch
from tokenizers import Tokenizer as RawTokenizer
from tokenizers import decoders, models, pre_tokenizers
from transformers import PreTrainedTokenizerFast, Qwen2Config, Qwen2ForCausalLM

from kvern.cache.kv_cache import KVCache
from kvern.config import SchedulerConfig
from kvern.generation.generator import StaticGenerator
from kvern.models.executor import ModelExecutor
from kvern.models.qwen import QwenConfig, QwenModel
from kvern.scheduler.batching import ContinuousBatcher


@pytest.fixture(scope="session")
def tiny_model():
    """Hugging Face's Qwen2 with two layers and random weights. The reference to match."""
    torch.manual_seed(0)
    config = Qwen2Config(
        vocab_size=260,
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        max_position_embeddings=128,
        bos_token_id=None,
        eos_token_id=None,
        pad_token_id=None,
    )
    return Qwen2ForCausalLM(config).eval()


@pytest.fixture(scope="session")
def tiny_qwen(tiny_model):
    """Kvern's own Qwen2 with the same weights as `tiny_model`."""
    config = QwenConfig.from_dict(tiny_model.config.to_dict())
    return QwenModel.from_weights(config, tiny_model.state_dict())


@pytest.fixture(scope="session")
def byte_tokenizer():
    """One token per UTF-8 byte, so a multi-byte character always spans several tokens."""
    vocab = {ch: i for i, ch in enumerate(sorted(pre_tokenizers.ByteLevel.alphabet()))}
    raw = RawTokenizer(models.BPE(vocab=vocab, merges=[]))
    raw.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    raw.decoder = decoders.ByteLevel()
    return PreTrainedTokenizerFast(
        tokenizer_object=raw,
        clean_up_tokenization_spaces=False,
        chat_template="{% for m in messages %}{{ m.role }}: {{ m.content }}\n{% endfor %}",
    )


@pytest.fixture
def make_batcher(tiny_qwen):
    def make(
        slots=2, eos=frozenset(), executor=None, blocks=400, block_size=4, prefix=True, **config
    ):
        cache = KVCache(tiny_qwen.config, blocks, block_size, torch.float32, prefix_caching=prefix)
        scheduler = SchedulerConfig(max_active_requests=slots, **config)
        return ContinuousBatcher(executor or ModelExecutor(tiny_qwen), cache, eos, scheduler)

    return make


@pytest.fixture
def alone(tiny_qwen):
    """What a request produces by itself, recomputing everything for every token."""
    generator = StaticGenerator(ModelExecutor(tiny_qwen))
    return lambda prompt, params: generator.generate(prompt, params, use_cache=False).token_ids
