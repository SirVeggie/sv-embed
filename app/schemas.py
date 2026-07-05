from __future__ import annotations

import base64
from typing import Annotated, Literal, Union

from pydantic import BaseModel, Field, field_validator


class TextInput(BaseModel):
    type: Literal["text"] = "text"
    text: str = Field(min_length=1)


class ImageBase64Input(BaseModel):
    type: Literal["image_base64"] = "image_base64"
    image_base64: str = Field(min_length=1)


EmbedInput = Annotated[
    Union[TextInput, ImageBase64Input],
    Field(discriminator="type"),
]


class EmbedRequest(BaseModel):
    inputs: list[EmbedInput] = Field(min_length=1)
    normalize: bool = True


class EmbedResultItem(BaseModel):
    index: int
    type: Literal["text", "image_base64"]
    embedding: list[float]


class EmbedResponse(BaseModel):
    model: str
    dimensions: int
    embeddings: list[EmbedResultItem]


class OpenAIEmbeddingRequest(BaseModel):
    input: str | list[str] = Field(min_length=1)
    model: str = "google/siglip-so400m-patch14-384"
    encoding_format: Literal["float", "base64"] = "float"

    @field_validator("input")
    @classmethod
    def validate_input(cls, value: str | list[str]) -> str | list[str]:
        if isinstance(value, str):
            if not value.strip():
                raise ValueError("input must not be empty")
            return value
        if not value:
            raise ValueError("input must not be empty")
        for item in value:
            if not item.strip():
                raise ValueError("input items must not be empty")
        return value


class OpenAIEmbeddingData(BaseModel):
    object: Literal["embedding"] = "embedding"
    embedding: list[float] | str
    index: int


class OpenAIUsage(BaseModel):
    prompt_tokens: int = 0
    total_tokens: int = 0


class OpenAIEmbeddingResponse(BaseModel):
    object: Literal["list"] = "list"
    data: list[OpenAIEmbeddingData]
    model: str
    usage: OpenAIUsage


class LlamaCppImageData(BaseModel):
    id: int
    data: str = Field(min_length=1)


class LlamaCppMultimodalContentItem(BaseModel):
    prompt_string: str = ""
    multimodal_data: list[str] = Field(default_factory=list)


class LlamaCppEmbeddingRequest(BaseModel):
    content: str | list[LlamaCppMultimodalContentItem] = Field(min_length=1)
    image_data: list[LlamaCppImageData] | None = None
    embd_normalize: bool | None = None


class LlamaCppEmbeddingResponse(BaseModel):
    embedding: list[float] | list[list[float]]


class HealthResponse(BaseModel):
    status: Literal["ok"] = "ok"
    model: str
    model_loaded: bool
    auth_required: bool
    device: str
    cuda_available: bool


def decode_base64_image(data: str) -> bytes:
    payload = data.strip()
    if payload.startswith("data:"):
        _, _, payload = payload.partition(",")
    try:
        return base64.b64decode(payload, validate=True)
    except Exception as exc:
        raise ValueError("invalid base64 image data") from exc
