from __future__ import annotations

import os
from pathlib import Path

from dotenv import load_dotenv

PROJECT_ROOT = Path(__file__).resolve().parent.parent
load_dotenv(PROJECT_ROOT / ".env")

API_KEY_ENV = "EMBED_API_KEY"
DEVICE_ENV = "EMBED_DEVICE"
CACHE_DIR_ENV = "EMBED_MODEL_CACHE_DIR"
DEFAULT_MODEL_CACHE_DIR = PROJECT_ROOT / ".model-cache"


def get_api_key() -> str | None:
    value = os.environ.get(API_KEY_ENV, "").strip()
    return value or None


def is_auth_enabled() -> bool:
    return get_api_key() is not None


def resolve_model_cache_dir() -> Path:
    override = os.environ.get(CACHE_DIR_ENV)
    if override:
        return Path(override).expanduser().resolve()
    return DEFAULT_MODEL_CACHE_DIR


def cuda_is_available() -> bool:
    import torch

    return torch.cuda.is_available()


def resolve_device() -> str:
    value = os.environ.get(DEVICE_ENV, "auto").strip().lower()
    if not value or value == "auto":
        from sentence_transformers.util import get_device_name

        return get_device_name()

    if value == "cpu":
        return "cpu"

    if value == "cuda" or value.startswith("cuda:"):
        if not cuda_is_available():
            raise RuntimeError(
                "EMBED_DEVICE requests CUDA, but PyTorch cannot access a GPU. "
                "Install a CUDA-enabled PyTorch build. See README GPU setup."
            )
        return value

    raise ValueError(
        f"Unsupported {DEVICE_ENV} value: {value!r}. Use auto, cpu, cuda, or cuda:N."
    )
