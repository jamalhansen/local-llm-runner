from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

import mlx_lm
from huggingface_hub import snapshot_download

DEFAULT_MODELS_DIR = Path("~/local-llm-models").expanduser()


def _resolve_models_dir(explicit: str | None) -> Path:
    if explicit:
        return Path(explicit).expanduser()
    env_dir = os.environ.get("LOCAL_LLM_MODELS_DIR")
    if env_dir:
        return Path(env_dir).expanduser()
    return DEFAULT_MODELS_DIR


def _resolve_model_path(models_dir_arg: str | None, name: str) -> Path:
    path = _resolve_models_dir(models_dir_arg) / name
    if not path.exists():
        raise FileNotFoundError(
            f"no model named {name!r} in {path.parent}. "
            f"Run `local-llm convert <source> {name}` first."
        )
    return path


def _dir_size(path: Path) -> int:
    return sum(f.stat().st_size for f in path.rglob("*") if f.is_file())


def _human_size(num_bytes: int) -> str:
    size = float(num_bytes)
    for unit in ("B", "KB", "MB", "GB"):
        if size < 1024:
            return f"{size:.1f}{unit}"
        size /= 1024
    return f"{size:.1f}TB"


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="local-llm", description="Run local LLMs on Apple Silicon via MLX."
    )
    parser.add_argument(
        "--models-dir",
        "-d",
        default=None,
        help="Where converted models live (default: $LOCAL_LLM_MODELS_DIR or ~/local-llm-models)",
    )

    subparsers = parser.add_subparsers(dest="command", required=True)

    subparsers.add_parser("models", help="List locally converted models")

    convert_parser = subparsers.add_parser(
        "convert", help="Convert (and quantize) a Hugging Face model into a local MLX model"
    )
    convert_parser.add_argument("source", help="Local path or Hugging Face repo id to convert")
    convert_parser.add_argument("name", help="Short name to save the converted model under")
    convert_parser.add_argument(
        "--no-quantize", action="store_true", help="Skip 4-bit quantization (uses much more memory)"
    )
    convert_parser.add_argument(
        "--dry-run", "-n", action="store_true", help="Report what would happen without converting"
    )

    generate_parser = subparsers.add_parser("generate", help="Run a single prompt against a model")
    generate_parser.add_argument("name", help="Model name (as saved by `convert`)")
    generate_parser.add_argument("--prompt", "-p", required=True, help="Prompt text")
    generate_parser.add_argument(
        "--max-tokens", "-m", type=int, default=256, help="Maximum tokens to generate (default: 256)"
    )
    generate_parser.add_argument(
        "--verbose", "-v", action="store_true", help="Stream tokens live as they're generated"
    )

    serve_parser = subparsers.add_parser(
        "serve", help="Start an OpenAI-compatible local server for a model"
    )
    serve_parser.add_argument("name", help="Model name (as saved by `convert`)")
    serve_parser.add_argument("--host", default="127.0.0.1", help="Host to bind (default: 127.0.0.1)")
    serve_parser.add_argument("--port", type=int, default=8080, help="Port to bind (default: 8080)")

    return parser


def _cmd_models(args: argparse.Namespace) -> int:
    models_dir = _resolve_models_dir(args.models_dir)
    if not models_dir.exists() or not any(models_dir.iterdir()):
        print(f"no models found in {models_dir}. Run `local-llm convert <source> <name>` first.")
        return 0
    for entry in sorted(p for p in models_dir.iterdir() if p.is_dir()):
        print(f"{entry.name}\t{_human_size(_dir_size(entry))}")
    return 0


def _cmd_convert(args: argparse.Namespace) -> int:
    models_dir = _resolve_models_dir(args.models_dir)
    dest = models_dir / args.name
    if dest.exists():
        print(f"error: model {args.name!r} already exists at {dest}", file=sys.stderr)
        return 1

    quantize = not args.no_quantize
    if args.dry_run:
        print(f"[dry-run] would convert {args.source!r} -> {dest} (quantize={quantize})")
        return 0

    source = args.source
    if not Path(source).exists():
        # mlx_lm.convert's model-card step re-checks the *full* upstream repo
        # snapshot with local_files_only=True, which fails if only the subset
        # of files mlx_lm needs (safetensors/config/tokenizer) got cached.
        # Pre-fetching the full snapshot here avoids that failure.
        print(f"fetching full snapshot for {source!r}...")
        source = snapshot_download(source)

    print(f"converting {args.source!r} -> {dest} (quantize={quantize})...")
    mlx_lm.convert(hf_path=source, mlx_path=str(dest), quantize=quantize)
    print(f"Done. Saved model {args.name!r} to {dest}")
    return 0


def _cmd_generate(args: argparse.Namespace) -> int:
    path = _resolve_model_path(args.models_dir, args.name)
    model, tokenizer = mlx_lm.load(str(path))

    prompt = args.prompt
    try:
        prompt = tokenizer.apply_chat_template(
            [{"role": "user", "content": args.prompt}],
            tokenize=False,
            add_generation_prompt=True,
        )
    except ValueError:
        pass  # base model with no chat template configured; fall back to the raw prompt

    text = mlx_lm.generate(
        model, tokenizer, prompt=prompt, max_tokens=args.max_tokens, verbose=args.verbose
    )
    if not args.verbose:
        print(text)
    return 0


def _cmd_serve(args: argparse.Namespace) -> int:
    path = _resolve_model_path(args.models_dir, args.name)
    argv = [
        "mlx_lm.server",
        "--model",
        str(path),
        "--host",
        args.host,
        "--port",
        str(args.port),
    ]
    os.execvp(argv[0], argv)


_COMMANDS = {
    "models": _cmd_models,
    "convert": _cmd_convert,
    "generate": _cmd_generate,
    "serve": _cmd_serve,
}


def main(argv: list[str] | None = None) -> int:
    parser = _build_parser()
    args = parser.parse_args(argv)
    try:
        return _COMMANDS[args.command](args)
    except FileNotFoundError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    except Exception as exc:  # noqa: BLE001 - CLI boundary, surface any failure clearly
        print(f"error: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
