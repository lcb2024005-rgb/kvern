from transformers import AutoModelForCausalLM, AutoTokenizer

from kvern.config import ModelConfig
from kvern.runtime.device import resolve_device, resolve_dtype


def load_model(config: ModelConfig):
    device = resolve_device(config.device)
    model = AutoModelForCausalLM.from_pretrained(
        config.name, dtype=resolve_dtype(config.dtype, device), use_safetensors=True
    )
    return model.to(device).eval()


def load_tokenizer(config: ModelConfig):
    return AutoTokenizer.from_pretrained(config.name)


def eos_token_ids(model) -> set[int]:
    """A model may declare one end token, several, or none."""
    ids = model.generation_config.eos_token_id
    if ids is None:
        return set()
    return {ids} if isinstance(ids, int) else set(ids)
