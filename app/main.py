from __future__ import annotations

import base64
import re
import struct
from contextlib import asynccontextmanager
from typing import Annotated

from fastapi import Depends, FastAPI, HTTPException

from app.auth import require_api_key
from app.config import cuda_is_available, is_auth_enabled

from app.embedding_service import (
    MODEL_NAME,
    BatchItem,
    EmbeddingService,
    image_from_bytes,
)
from app.schemas import (
    EmbedRequest,
    EmbedResponse,
    EmbedResultItem,
    HealthResponse,
    ImageBase64Input,
    LlamaCppEmbeddingRequest,
    LlamaCppEmbeddingResponse,
    LlamaCppImageData,
    LlamaCppMultimodalContentItem,
    OpenAIEmbeddingData,
    OpenAIEmbeddingRequest,
    OpenAIEmbeddingResponse,
    OpenAIUsage,
    TextInput,
    decode_base64_image,
)

IMG_PLACEHOLDER_RE = re.compile(r"\[img-(\d+)\]")

embedding_service = EmbeddingService()


def get_service() -> EmbeddingService:
    return embedding_service


def inputs_to_batch_items(inputs: list[TextInput | ImageBase64Input]) -> list[BatchItem]:
    items: list[BatchItem] = []
    for item in inputs:
        if isinstance(item, TextInput):
            items.append(BatchItem(kind="text", value=item.text))
            continue
        try:
            image_bytes = decode_base64_image(item.image_base64)
            image = image_from_bytes(image_bytes)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        items.append(BatchItem(kind="image", value=image))
    return items


def image_batch_item_from_llama_data(data: str) -> BatchItem:
    try:
        image_bytes = decode_base64_image(data)
        image = image_from_bytes(image_bytes)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    return BatchItem(kind="image", value=image)


def llama_string_content_to_batch_items(
    content: str,
    image_data: list[LlamaCppImageData] | None,
) -> list[BatchItem]:
    if image_data:
        images_by_id = {entry.id: entry for entry in image_data}
        placeholders = IMG_PLACEHOLDER_RE.findall(content)
        if placeholders:
            items: list[BatchItem] = []
            for img_id_str in placeholders:
                entry = images_by_id.get(int(img_id_str))
                if entry is None:
                    raise HTTPException(
                        status_code=400,
                        detail=f"image_data missing id {img_id_str}",
                    )
                items.append(image_batch_item_from_llama_data(entry.data))
            return items

        items = [
            image_batch_item_from_llama_data(entry.data) for entry in image_data
        ]
        if items:
            return items

    stripped = content.strip()
    if not stripped:
        raise HTTPException(status_code=400, detail="content must not be empty")
    return [BatchItem(kind="text", value=content)]


def llama_content_to_batch_items(
    content: str | list[LlamaCppMultimodalContentItem],
    image_data: list[LlamaCppImageData] | None,
) -> list[BatchItem]:
    if isinstance(content, str):
        return llama_string_content_to_batch_items(content, image_data)

    items = []
    for entry in content:
        if entry.multimodal_data:
            for payload in entry.multimodal_data:
                items.append(image_batch_item_from_llama_data(payload))
            continue
        if not entry.prompt_string.strip():
            raise HTTPException(
                status_code=400,
                detail="each content item needs prompt_string or multimodal_data",
            )
        items.append(BatchItem(kind="text", value=entry.prompt_string))
    return items


def to_openai_embedding_payload(
    embedding: list[float],
    *,
    encoding_format: str,
) -> list[float] | str:
    if encoding_format == "base64":
        packed = struct.pack(f"{len(embedding)}f", *embedding)
        return base64.b64encode(packed).decode("ascii")
    return embedding


@asynccontextmanager
async def lifespan(app: FastAPI):
    embedding_service.load()
    yield


app = FastAPI(
    title="Embed Server",
    description="Multimodal embedding service powered by SigLIP",
    lifespan=lifespan,
)


@app.get("/health", response_model=HealthResponse)
def health(
    service: Annotated[EmbeddingService, Depends(get_service)],
) -> HealthResponse:
    return HealthResponse(
        model=MODEL_NAME,
        model_loaded=service.is_loaded,
        auth_required=is_auth_enabled(),
        device=service.device,
        cuda_available=cuda_is_available(),
    )


@app.post("/embed", response_model=EmbedResponse, dependencies=[Depends(require_api_key)])
def embed(
    body: EmbedRequest,
    service: Annotated[EmbeddingService, Depends(get_service)],
) -> EmbedResponse:
    batch_items = inputs_to_batch_items(body.inputs)
    vectors = service.encode_batch(batch_items, normalize=body.normalize)
    results = [
        EmbedResultItem(
            index=index,
            type=body.inputs[index].type,
            embedding=vector,
        )
        for index, vector in enumerate(vectors)
    ]
    return EmbedResponse(
        model=MODEL_NAME,
        dimensions=service.dimensions(),
        embeddings=results,
    )


@app.post(
    "/v1/embeddings",
    response_model=OpenAIEmbeddingResponse,
    dependencies=[Depends(require_api_key)],
)
def openai_embeddings(
    body: OpenAIEmbeddingRequest,
    service: Annotated[EmbeddingService, Depends(get_service)],
) -> OpenAIEmbeddingResponse:
    texts = [body.input] if isinstance(body.input, str) else list(body.input)
    vectors = service.encode_texts(texts, normalize=True)
    data = [
        OpenAIEmbeddingData(
            embedding=to_openai_embedding_payload(
                vector,
                encoding_format=body.encoding_format,
            ),
            index=index,
        )
        for index, vector in enumerate(vectors)
    ]
    return OpenAIEmbeddingResponse(
        data=data,
        model=body.model,
        usage=OpenAIUsage(),
    )


@app.post(
    "/embedding",
    response_model=LlamaCppEmbeddingResponse,
    dependencies=[Depends(require_api_key)],
)
def llama_cpp_embedding(
    body: LlamaCppEmbeddingRequest,
    service: Annotated[EmbeddingService, Depends(get_service)],
) -> LlamaCppEmbeddingResponse:
    normalize = True if body.embd_normalize is None else body.embd_normalize
    batch_items = llama_content_to_batch_items(body.content, body.image_data)
    vectors = service.encode_batch(batch_items, normalize=normalize)

    if isinstance(body.content, str) and len(vectors) == 1:
        return LlamaCppEmbeddingResponse(embedding=vectors[0])
    return LlamaCppEmbeddingResponse(embedding=vectors)
