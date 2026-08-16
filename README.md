# local-llm

Run local LLMs on Apple Silicon via [MLX](https://github.com/ml-explore/mlx),
without needing Ollama or Hugging Face Hub access. Built for the case where
you get model weights from somewhere other than the public Hub (an internal
Artifactory mirror, for example) as a local Hugging Face-format folder
(`config.json`, tokenizer files, `.safetensors`), and just need to convert,
quantize, and run them.

## What it does

- **`convert`**: converts (and by default 4-bit quantizes) a Hugging Face
  format model into MLX format, saved locally under a short name.
- **`models`**: lists locally converted models and their on-disk size.
- **`generate`**: runs a single prompt against a converted model, applying
  the model's chat template automatically when one is configured.
- **`serve`**: starts `mlx_lm`'s built-in OpenAI-compatible HTTP server
  (`/v1/chat/completions`) against a converted model.

All of this is a thin wrapper around [`mlx-lm`](https://pypi.org/project/mlx-lm/)
— there's very little custom logic here beyond short-name-to-local-path
resolution and one real bug workaround (see below).

## Installation

Requires Apple Silicon (M-series). `mlx-lm` doesn't run on Intel Macs.

```bash
cd ~/projects/local-llm
uv sync
```

Run with `uv run local-llm ...`, or `uv tool install .` to put `local-llm`
on your PATH globally.

## Usage

```bash
# Convert a model you already have locally (e.g. pulled from an internal
# Artifactory mirror) into a quantized MLX model saved under a short name
local-llm convert /path/to/downloaded/model smol

# Convert directly from a public Hugging Face repo id
local-llm convert HuggingFaceTB/SmolLM2-135M-Instruct smol

# Skip quantization (uses much more memory, rarely what you want)
local-llm convert /path/to/model smol --no-quantize

# See what would happen without converting anything
local-llm convert /path/to/model smol --dry-run

# List what's been converted, with size on disk
local-llm models

# Run a single prompt
local-llm generate smol --prompt "What is a Python list comprehension?"

# Stream tokens live instead of waiting for the full response
local-llm generate smol --prompt "..." --verbose

# Start an OpenAI-compatible server on the model
local-llm serve smol
```

Models directory resolution order: `--models-dir`/`-d` flag →
`LOCAL_LLM_MODELS_DIR` env var → `~/local-llm-models` default.

## Known issues and workarounds

**Converting directly from a Hugging Face repo id can fail in upstream
`mlx-lm`, and this tool works around it.** `mlx_lm.convert`'s model-card-writing
step re-checks the repo's *complete* upstream file listing with
`local_files_only=True` (no network fallback), even though the actual
conversion only needs a small subset of files (safetensors, config,
tokenizer). If the repo has extra files outside that subset (README, ONNX
exports, etc.) that weren't part of the initial filtered download, this
check fails and aborts the *entire* conversion, including the actual model
weights, which never get written. `convert` in this tool works around it by
pre-fetching the full snapshot with `huggingface_hub.snapshot_download()`
whenever the source isn't already an existing local path, before calling
into `mlx_lm.convert`. Converting from an already-local model directory
(the normal case, Artifactory pulls mainly) was never affected by this,
since `mlx_lm` skips that check entirely when the source already exists on
disk.

**`serve`'s `/v1/chat/completions` will try to load a *different* model
from the Hub if the request's `"model"` field doesn't match what's loaded.**
`mlx_lm.server` supports multi-model serving, and treats an unrecognized
`model` value in the request body as an instruction to fetch that model
from the Hugging Face Hub. Omit the `model` field entirely (or check
`GET /v1/models` for the exact id it expects, which is the model's full
local path) rather than passing the short name you gave `convert`.

## CLI reference

| Command | Args | Flags |
|---|---|---|
| `local-llm models` | | `--models-dir/-d` |
| `local-llm convert <source> <name>` | source (local path or HF repo id), name | `--models-dir/-d`, `--no-quantize`, `--dry-run/-n` |
| `local-llm generate <name>` | model name | `--models-dir/-d`, `--prompt/-p` (required), `--max-tokens/-m`, `--verbose/-v` |
| `local-llm serve <name>` | model name | `--models-dir/-d`, `--host`, `--port` |

## Project structure

```
src/local_llm/
  cli.py    # argparse entrypoint + all four subcommands
tests/
  test_cli.py   # mocks mlx_lm/huggingface_hub calls, no real downloads in the test suite
```

## Verified against a real model

This was built and tested end-to-end against a real, small instruct model
(`HuggingFaceTB/SmolLM2-135M-Instruct`): both `convert` source paths (local
directory and bare repo id), `generate` with chat template applied, and
`serve` answering a real `/v1/chat/completions` request, not just unit
tests against mocks.

## Development

```bash
make test          # uv run pytest
make check          # ruff lint check
make fix            # ruff lint fix
make pre-commit      # ruff + pytest + security scan
```
