from __future__ import annotations

import io
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import numpy as np
from PIL import Image
from sentence_transformers import SentenceTransformer

from app.config import resolve_device, resolve_model_cache_dir

MODEL_NAME = "google/siglip-so400m-patch14-384"


@dataclass(frozen=True)
class BatchItem:
    kind: Literal["text", "image"]
    value: str | Image.Image


class EmbeddingService:
    def __init__(
        self,
        model_name: str = MODEL_NAME,
        cache_dir: Path | None = None,
        device: str | None = None,
    ) -> None:
        self.model_name = model_name
        self.cache_dir = cache_dir or resolve_model_cache_dir()
        self.device = device or resolve_device()
        self._model: SentenceTransformer | None = None

    @property
    def is_loaded(self) -> bool:
        return self._model is not None

    def load(self) -> None:
        if self._model is None:
            self.cache_dir.mkdir(parents=True, exist_ok=True)
            self._model = SentenceTransformer(
                self.model_name,
                device=self.device,
                model_kwargs={"cache_dir": str(self.cache_dir)},
            )

    def _encode_payloads(
        self,
        payloads: list[str] | list[Image.Image],
        *,
        normalize: bool,
    ) -> list[list[float]]:
        assert self._model is not None
        vectors = self._model.encode(
            payloads,
            normalize_embeddings=normalize,
            convert_to_numpy=True,
        )
        if isinstance(vectors, np.ndarray):
            if vectors.ndim == 1:
                vectors = vectors.reshape(1, -1)
            elif vectors.ndim != 2:
                raise RuntimeError(
                    f"unexpected embedding shape from model: {vectors.shape}"
                )
            matrix = vectors
        else:
            matrix = np.asarray(vectors)
            if matrix.ndim == 1:
                matrix = matrix.reshape(1, -1)

        results = [row.tolist() for row in matrix]
        expected_dim = self.dimensions()
        for index, vector in enumerate(results):
            if len(vector) != expected_dim:
                raise RuntimeError(
                    f"embedding at index {index} has length {len(vector)}, "
                    f"expected {expected_dim}"
                )
        return results

    def encode_batch(
        self,
        items: list[BatchItem],
        *,
        normalize: bool = True,
    ) -> list[list[float]]:
        self.load()
        assert self._model is not None

        if not items:
            return []

        modalities = {item.kind for item in items}
        if len(modalities) == 1:
            payloads: list[str] | list[Image.Image] = [item.value for item in items]
            return self._encode_payloads(payloads, normalize=normalize)

        text_indices: list[int] = []
        image_indices: list[int] = []
        texts: list[str] = []
        images: list[Image.Image] = []

        for index, item in enumerate(items):
            if item.kind == "text":
                text_indices.append(index)
                texts.append(item.value)  # type: ignore[arg-type]
            else:
                image_indices.append(index)
                images.append(item.value)  # type: ignore[arg-type]

        results: list[list[float] | None] = [None] * len(items)
        if texts:
            for index, vector in zip(
                text_indices,
                self._encode_payloads(texts, normalize=normalize),
                strict=True,
            ):
                results[index] = vector
        if images:
            for index, vector in zip(
                image_indices,
                self._encode_payloads(images, normalize=normalize),
                strict=True,
            ):
                results[index] = vector

        missing = [index for index, vector in enumerate(results) if vector is None]
        if missing:
            raise RuntimeError(f"missing embeddings for indices: {missing}")
        return results  # type: ignore[return-value]

    def encode_texts(
        self,
        texts: list[str],
        *,
        normalize: bool = True,
    ) -> list[list[float]]:
        items = [BatchItem(kind="text", value=text) for text in texts]
        return self.encode_batch(items, normalize=normalize)

    def dimensions(self) -> int:
        self.load()
        assert self._model is not None
        return int(self._model.get_embedding_dimension())


def image_from_bytes(data: bytes) -> Image.Image:
    try:
        image = Image.open(io.BytesIO(data))
        image.load()
        return image.convert("RGB")
    except Exception as exc:
        raise ValueError("failed to decode image bytes") from exc
