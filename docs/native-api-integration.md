# Native `/embed` API Integration Guide

Use this document when wiring another application (or coding agent) to the embed server's native multimodal API.

## Base URL

Default local base URL:

```
http://localhost:8100
```

## Endpoint

```
POST /embed
Content-Type: application/json
Authorization: Bearer <EMBED_API_KEY>   # required when EMBED_API_KEY is set in server .env
```

Check `GET /health` for `auth_required: true` when the server expects a bearer token.

## Request schema

```json
{
  "inputs": [
    { "type": "text", "text": "string" },
    { "type": "image_base64", "image_base64": "string" }
  ],
  "normalize": true
}
```

| Field | Type | Required | Description |
| --- | --- | --- | --- |
| `inputs` | array | yes | One or more embedding items. Order is preserved in the response. |
| `inputs[].type` | `"text"` or `"image_base64"` | yes | Discriminator for each item. |
| `inputs[].text` | string | when `type` is `text` | Text to embed. Must be non-empty. |
| `inputs[].image_base64` | string | when `type` is `image_base64` | Base64-encoded image bytes. Data URLs (`data:image/png;base64,...`) are accepted. |
| `normalize` | boolean | no | L2-normalize vectors. Default: `true`. |

### Batch rules

- Send text-only batches, image-only batches, or mixed batches.
- Mixed batches are encoded per modality internally, then returned in request order.
- Each item is embedded independently.
- Text and image vectors live in the same SigLIP embedding space, so cosine similarity is meaningful across modalities.

## Response schema

```json
{
  "model": "google/siglip-so400m-patch14-384",
  "dimensions": 1152,
  "embeddings": [
    {
      "index": 0,
      "type": "text",
      "embedding": [0.0123, -0.0456]
    }
  ]
}
```

| Field | Type | Description |
| --- | --- | --- |
| `model` | string | Model identifier used for inference. |
| `dimensions` | integer | Vector length for every embedding. |
| `embeddings` | array | Results in request order. |
| `embeddings[].index` | integer | Zero-based position in the original `inputs` array. |
| `embeddings[].type` | string | Echoes the request item type. |
| `embeddings[].embedding` | float[] | Embedding vector with length `dimensions`. |

### Common client mistake

The native `/embed` response does **not** have a top-level `embedding` field. Read vectors from:

```ts
response.embeddings[0].embedding
```

If you read `response.embedding`, you will get `undefined` and it can look like "empty embeddings".

## Base64 image encoding

1. Read image bytes from disk, buffer, or download.
2. Base64-encode the raw bytes.
3. Optionally prefix with a data URL (`data:image/jpeg;base64,`).
4. Do not URL-encode the base64 string in JSON.

Supported formats depend on Pillow decoding (JPEG, PNG, WebP, GIF, etc.).

## Error handling

Clients should handle these cases:

| Status | Cause | Client action |
| --- | --- | --- |
| `401` | Missing or invalid bearer token when auth is enabled | Send `Authorization: Bearer <EMBED_API_KEY>`. |
| `422` | Invalid JSON schema (missing fields, empty text, bad discriminator) | Fix request payload. |
| `400` | Invalid base64 or undecodable image bytes | Re-encode image and retry. |
| `500` | Model/runtime failure | Retry with backoff; check server logs. |
| Network errors | Server unreachable | Retry or surface connectivity issue. |

FastAPI validation errors (`422`) return a JSON body with field-level details.

## TypeScript client example

```typescript
type EmbedInput =
  | { type: "text"; text: string }
  | { type: "image_base64"; image_base64: string };

type EmbedRequest = {
  inputs: EmbedInput[];
  normalize?: boolean;
};

type EmbedResultItem = {
  index: number;
  type: "text" | "image_base64";
  embedding: number[];
};

type EmbedResponse = {
  model: string;
  dimensions: number;
  embeddings: EmbedResultItem[];
};

const EMBED_SERVER_URL = "http://localhost:8100";
const EMBED_API_KEY = process.env.EMBED_API_KEY ?? "";

export async function embedBatch(request: EmbedRequest): Promise<EmbedResponse> {
  const headers: Record<string, string> = { "Content-Type": "application/json" };
  if (EMBED_API_KEY) {
    headers.Authorization = `Bearer ${EMBED_API_KEY}`;
  }

  const response = await fetch(`${EMBED_SERVER_URL}/embed`, {
    method: "POST",
    headers,
    body: JSON.stringify(request),
  });

  if (!response.ok) {
    const detail = await response.text();
    throw new Error(`embed failed (${response.status}): ${detail}`);
  }

  return response.json() as Promise<EmbedResponse>;
}

export async function embedText(texts: string[]): Promise<number[][]> {
  const result = await embedBatch({
    inputs: texts.map((text) => ({ type: "text", text })),
    normalize: true,
  });
  return result.embeddings.map((item) => item.embedding);
}

export async function embedImageBase64(images: string[]): Promise<number[][]> {
  const result = await embedBatch({
    inputs: images.map((image_base64) => ({
      type: "image_base64",
      image_base64,
    })),
    normalize: true,
  });
  return result.embeddings.map((item) => item.embedding);
}
```

## Python client example

```python
from __future__ import annotations

import base64
import os
from pathlib import Path
from typing import Literal, TypedDict

import httpx

EMBED_SERVER_URL = "http://localhost:8100"
EMBED_API_KEY = os.environ.get("EMBED_API_KEY", "")


class TextInput(TypedDict):
    type: Literal["text"]
    text: str


class ImageInput(TypedDict):
    type: Literal["image_base64"]
    image_base64: str


EmbedInput = TextInput | ImageInput


def embed_batch(
    inputs: list[EmbedInput],
    *,
    normalize: bool = True,
    base_url: str = EMBED_SERVER_URL,
) -> list[list[float]]:
    headers = {}
    if EMBED_API_KEY:
        headers["Authorization"] = f"Bearer {EMBED_API_KEY}"

    response = httpx.post(
        f"{base_url}/embed",
        json={"inputs": inputs, "normalize": normalize},
        headers=headers,
        timeout=120.0,
    )
    response.raise_for_status()
    payload = response.json()
    return [item["embedding"] for item in payload["embeddings"]]


def embed_texts(texts: list[str], *, base_url: str = EMBED_SERVER_URL) -> list[list[float]]:
    inputs: list[EmbedInput] = [{"type": "text", "text": text} for text in texts]
    return embed_batch(inputs, base_url=base_url)


def embed_image_file(path: str | Path, *, base_url: str = EMBED_SERVER_URL) -> list[float]:
    image_b64 = base64.b64encode(Path(path).read_bytes()).decode("ascii")
    vectors = embed_batch(
        [{"type": "image_base64", "image_base64": image_b64}],
        base_url=base_url,
    )
    return vectors[0]
```

## curl examples

Text-only batch:

```bash
curl -X POST http://localhost:8100/embed \
  -H "Content-Type: application/json" \
  -d '{
    "inputs": [
      {"type": "text", "text": "a dog in a park"},
      {"type": "text", "text": "a cat on a sofa"}
    ],
    "normalize": true
  }'
```

Image-only batch:

```bash
curl -X POST http://localhost:8100/embed \
  -H "Content-Type: application/json" \
  -d '{
    "inputs": [
      {"type": "image_base64", "image_base64": "<BASE64_IMAGE>"}
    ]
  }'
```

## Implementation checklist for another app

1. Add configurable `EMBED_SERVER_URL` and `EMBED_API_KEY`.
2. Build `inputs` arrays for text and/or base64 image items.
3. POST to `/embed` with `Content-Type: application/json`.
4. Include `Authorization: Bearer <EMBED_API_KEY>` when the server has auth enabled.
5. Read `embeddings[n].embedding` in the same order as `inputs`.
6. Handle `401`, `400`, `422`, and `5xx` responses explicitly.
7. Cache vectors locally if the same content will be queried repeatedly.

## Notes

- Prefer `/embed` for multimodal workloads.
- Use `/v1/embeddings` only for OpenAI-compatible text clients.
- Use `/embedding` only when integrating with existing llama.cpp client code.
- `/embedding` resolves `[img-N]` placeholders against `image_data` ids. SigLIP does not produce one pooled text+image vector from a mixed prompt.
