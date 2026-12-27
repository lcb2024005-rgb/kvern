import json
from pathlib import Path

import torch
from huggingface_hub import snapshot_download
from safetensors import SafetensorError, safe_open
from transformers import AutoTokenizer

from kvern.config import ModelConfig
from kvern.exceptions import ModelLoadError
from kvern.models.qwen import QwenConfig, QwenModel
from kvern.runtime.device import resolve_device, resolve_dtype


def model_folder(config: ModelConfig) -> Path:
    """Return the local folder of the model, downloading it first if necessary."""
    if Path(config.name).is_dir():
        return Path(config.name)
    # Only data files. Weights stored as pickles could run code, so they are never fetched.
    patterns = ["*.json", "*.safetensors", "*.txt", "*.jinja"]
    return Path(snapshot_download(config.name, revision=config.revision, allow_patterns=patterns))


def load_model(config: ModelConfig) -> QwenModel:
    device = resolve_device(config.device)
    dtype = resolve_dtype(config.dtype, device)
    folder = model_folder(config)
    raw = _read_json(folder / "config.json")
    if raw is None:
        raise ModelLoadError(f"no config.json in {folder}")
    # Generation stops on more tokens than config.json names, for example at a turn's end.
    generation = _read_json(folder / "generation_config.json") or {}
    try:
        model_config = QwenConfig.from_dict(raw, eos_token_ids=generation.get("eos_token_id"))
    except KeyError as error:
        raise ModelLoadError(f"config.json in {folder} lacks {error}") from None
    return QwenModel.from_weights(model_config, _read_weights(folder, device), device, dtype)


def load_tokenizer(config: ModelConfig):
    return AutoTokenizer.from_pretrained(model_folder(config))


def _read_json(path: Path) -> dict | None:
    if not path.is_file():
        return None
    try:
        content = json.loads(path.read_text(encoding="utf-8"))
    except ValueError as error:
        raise ModelLoadError(f"{path} is not valid JSON: {error}") from None
    if not isinstance(content, dict):
        raise ModelLoadError(f"{path} does not contain a JSON object")
    return content


def _read_weights(folder: Path, device: torch.device) -> dict[str, torch.Tensor]:
    index = _read_json(folder / "model.safetensors.index.json")
    if index is not None and not index.get("weight_map"):
        raise ModelLoadError(f"model.safetensors.index.json in {folder} lists no weights")
    names = sorted(set(index["weight_map"].values())) if index else ["model.safetensors"]
    weights = {}
    for name in names:
        # The index comes from the checkpoint, so do not let it point outside the folder.
        if Path(name).name != name or not (folder / name).is_file():
            raise ModelLoadError(f"weight file {name!r} is missing from {folder}")
        try:
            with safe_open(folder / name, framework="pt", device=str(device)) as file:
                weights.update({key: file.get_tensor(key) for key in file.keys()})  # noqa: SIM118
        except SafetensorError as error:
            raise ModelLoadError(f"{folder / name} is damaged: {error}") from None
    return weights
