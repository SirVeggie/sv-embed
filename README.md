# Embed Server

FastAPI service that hosts multimodal embeddings with `google/siglip-so400m-patch14-384` via `sentence-transformers`.

## Setup

```bash
python -m venv .venv
.venv\Scripts\activate
pip install -e .
copy .env.example .env
```

Edit `.env` and set `EMBED_API_KEY` to protect embedding endpoints. When `EMBED_API_KEY` is unset, embedding endpoints remain open for local development.

On startup, the server downloads and loads the model from Hugging Face into `.model-cache/` in the project folder. The first launch can take a while.

To remove all downloaded model files, stop the server and delete `.model-cache/`.

To use a different cache location, set `EMBED_MODEL_CACHE_DIR` before starting the server.

## GPU setup (NVIDIA)

The default `pip install` pulls a CPU-only PyTorch build. For NVIDIA GPU inference, run `install-gpu.cmd`, which removes any existing CPU torch and installs the CUDA build:

```bash
install-gpu.cmd      # Windows
./install-gpu.sh     # Linux (uv; cu132 by default, TORCH_INDEX=<url> for another CUDA build)
```

If you install manually, uninstall the existing torch first or pip may keep the CPU build:

```bash
.venv\Scripts\pip uninstall -y torch torchvision torchaudio
.venv\Scripts\pip install torch --index-url https://download.pytorch.org/whl/cu124
.venv\Scripts\pip install -e .
```

Set in `.env`:

```env
EMBED_DEVICE=cuda
```

Use `auto` to pick the best available device, or `cpu` to force CPU. `GET /health` reports `device` and `cuda_available`.

## Run

`run.cmd` starts the server on **port 8100**:

```text
run.cmd
```

Or manually:

```bash
uvicorn app.main:app --host 0.0.0.0 --port 8100
```

## Endpoints

| Endpoint | Purpose |
| --- | --- |
| `GET /health` | Service health and model load status |
| `POST /embed` | Native multimodal batch API (text and base64 images) |
| `POST /v1/embeddings` | OpenAI-compatible text embeddings |
| `POST /embedding` | llama.cpp-style compatibility (best-effort; see below) |

### `/embedding` compatibility notes

This endpoint is a practical adapter for existing llama.cpp clients, not a full behavioral match:

- SigLIP embeds text and images as separate vectors; it does not pool text and image into one joint embedding like some llama.cpp multimodal models.
- When `content` contains `[img-N]` placeholders, images are embedded in placeholder order.
- When `image_data` is provided without placeholders, all images are embedded in array order.
- Surrounding text in a prompt is not combined into a single multimodal vector.

For integrating the native `/embed` API into another app, see [docs/native-api-integration.md](docs/native-api-integration.md).

## Authentication

When `EMBED_API_KEY` is set in `.env`, all embedding endpoints require:

```http
Authorization: Bearer <EMBED_API_KEY>
```

`GET /health` stays public and reports `auth_required`.

## Examples

### Native multimodal batch

```bash
curl -X POST http://localhost:8100/embed ^
  -H "Content-Type: application/json" ^
  -H "Authorization: Bearer your-secret-key-here" ^
  -d "{\"inputs\":[{\"type\":\"text\",\"text\":\"a dog in a park\"},{\"type\":\"text\",\"text\":\"a cat on a sofa\"}],\"normalize\":true}"
```

### OpenAI-compatible text embeddings

```bash
curl -X POST http://localhost:8100/v1/embeddings ^
  -H "Content-Type: application/json" ^
  -H "Authorization: Bearer your-secret-key-here" ^
  -d "{\"input\":[\"hello\",\"world\"],\"model\":\"google/siglip-so400m-patch14-384\",\"encoding_format\":\"float\"}"
```

### llama.cpp-style text embedding

```bash
curl -X POST http://localhost:8100/embedding ^
  -H "Content-Type: application/json" ^
  -H "Authorization: Bearer your-secret-key-here" ^
  -d "{\"content\":\"hello there\"}"
```

### llama.cpp-style image embedding

```bash
curl -X POST http://localhost:8100/embedding ^
  -H "Content-Type: application/json" ^
  -H "Authorization: Bearer your-secret-key-here" ^
  -d "{\"content\":\"Image: [img-1].\",\"image_data\":[{\"id\":1,\"data\":\"<BASE64_IMAGE>\"}]}"
```
