import pytest

from local_llm import cli


class TestResolveModelsDir:
    def test_explicit_wins(self, tmp_path, monkeypatch):
        monkeypatch.setenv("LOCAL_LLM_MODELS_DIR", str(tmp_path / "env"))
        assert cli._resolve_models_dir(str(tmp_path / "explicit")) == tmp_path / "explicit"

    def test_env_var_used_when_no_explicit(self, tmp_path, monkeypatch):
        monkeypatch.setenv("LOCAL_LLM_MODELS_DIR", str(tmp_path / "env"))
        assert cli._resolve_models_dir(None) == tmp_path / "env"

    def test_default_when_nothing_set(self, monkeypatch):
        monkeypatch.delenv("LOCAL_LLM_MODELS_DIR", raising=False)
        assert cli._resolve_models_dir(None) == cli.DEFAULT_MODELS_DIR


class TestResolveModelPath:
    def test_missing_model_raises_with_hint(self, tmp_path):
        with pytest.raises(FileNotFoundError, match="local-llm convert"):
            cli._resolve_model_path(str(tmp_path), "nope")

    def test_existing_model_returns_path(self, tmp_path):
        (tmp_path / "smol").mkdir()
        assert cli._resolve_model_path(str(tmp_path), "smol") == tmp_path / "smol"


class TestHumanSize:
    def test_bytes(self):
        assert cli._human_size(500) == "500.0B"

    def test_megabytes(self):
        assert cli._human_size(5 * 1024 * 1024) == "5.0MB"

    def test_gigabytes(self):
        assert cli._human_size(2 * 1024**3) == "2.0GB"


class TestCmdModels:
    def test_empty_dir_reports_none_found(self, tmp_path, capsys):
        args = argparse_ns(models_dir=str(tmp_path))
        assert cli._cmd_models(args) == 0
        assert "no models found" in capsys.readouterr().out

    def test_lists_models_with_sizes(self, tmp_path, capsys):
        model_dir = tmp_path / "smol"
        model_dir.mkdir()
        (model_dir / "weights.bin").write_bytes(b"x" * 2048)
        args = argparse_ns(models_dir=str(tmp_path))
        assert cli._cmd_models(args) == 0
        out = capsys.readouterr().out
        assert "smol" in out
        assert "2.0KB" in out


class TestCmdConvert:
    def test_refuses_when_destination_exists(self, tmp_path, capsys):
        (tmp_path / "smol").mkdir()
        args = argparse_ns(models_dir=str(tmp_path), source="ignored", name="smol", no_quantize=False, dry_run=False)
        assert cli._cmd_convert(args) == 1
        assert "already exists" in capsys.readouterr().err

    def test_dry_run_does_not_call_convert(self, tmp_path, capsys, monkeypatch):
        monkeypatch.setattr(cli.mlx_lm, "convert", _fail_if_called)
        args = argparse_ns(
            models_dir=str(tmp_path), source=str(tmp_path / "src"), name="smol", no_quantize=False, dry_run=True
        )
        assert cli._cmd_convert(args) == 0
        assert "[dry-run]" in capsys.readouterr().out

    def test_local_source_skips_snapshot_download(self, tmp_path, monkeypatch):
        source = tmp_path / "src"
        source.mkdir()
        calls = {}
        monkeypatch.setattr(cli, "snapshot_download", _fail_if_called)
        monkeypatch.setattr(
            cli.mlx_lm, "convert", lambda **kw: calls.update(kw)
        )
        args = argparse_ns(
            models_dir=str(tmp_path), source=str(source), name="smol", no_quantize=False, dry_run=False
        )
        assert cli._cmd_convert(args) == 0
        assert calls["hf_path"] == str(source)
        assert calls["quantize"] is True

    def test_repo_id_source_prefetches_full_snapshot(self, tmp_path, monkeypatch):
        fetched_path = str(tmp_path / "hf-cache" / "snapshot")
        monkeypatch.setattr(cli, "snapshot_download", lambda repo_id: fetched_path)
        calls = {}
        monkeypatch.setattr(cli.mlx_lm, "convert", lambda **kw: calls.update(kw))
        args = argparse_ns(
            models_dir=str(tmp_path),
            source="someorg/some-model",
            name="smol",
            no_quantize=True,
            dry_run=False,
        )
        assert cli._cmd_convert(args) == 0
        assert calls["hf_path"] == fetched_path
        assert calls["quantize"] is False


class TestCmdGenerate:
    def test_applies_chat_template_when_available(self, tmp_path, monkeypatch):
        (tmp_path / "smol").mkdir()
        tokenizer = _FakeTokenizer(has_template=True)
        monkeypatch.setattr(cli.mlx_lm, "load", lambda path: (object(), tokenizer))
        captured = {}
        monkeypatch.setattr(
            cli.mlx_lm, "generate", lambda model, tok, prompt, max_tokens, verbose: captured.update(prompt=prompt) or "reply"
        )
        args = argparse_ns(models_dir=str(tmp_path), name="smol", prompt="hi", max_tokens=10, verbose=False)
        assert cli._cmd_generate(args) == 0
        assert captured["prompt"] == "TEMPLATED(hi)"

    def test_falls_back_to_raw_prompt_without_template(self, tmp_path, monkeypatch):
        (tmp_path / "smol").mkdir()
        tokenizer = _FakeTokenizer(has_template=False)
        monkeypatch.setattr(cli.mlx_lm, "load", lambda path: (object(), tokenizer))
        captured = {}
        monkeypatch.setattr(
            cli.mlx_lm, "generate", lambda model, tok, prompt, max_tokens, verbose: captured.update(prompt=prompt) or "reply"
        )
        args = argparse_ns(models_dir=str(tmp_path), name="smol", prompt="hi", max_tokens=10, verbose=False)
        assert cli._cmd_generate(args) == 0
        assert captured["prompt"] == "hi"

    def test_missing_model_raises(self, tmp_path):
        args = argparse_ns(models_dir=str(tmp_path), name="nope", prompt="hi", max_tokens=10, verbose=False)
        with pytest.raises(FileNotFoundError):
            cli._cmd_generate(args)


class TestCmdServe:
    def test_execs_mlx_lm_server_with_resolved_path(self, tmp_path, monkeypatch):
        (tmp_path / "smol").mkdir()
        captured = {}
        monkeypatch.setattr(cli.os, "execvp", lambda prog, argv: captured.update(prog=prog, argv=argv))
        args = argparse_ns(models_dir=str(tmp_path), name="smol", host="127.0.0.1", port=9000)
        cli._cmd_serve(args)
        assert captured["prog"] == "mlx_lm.server"
        assert str(tmp_path / "smol") in captured["argv"]
        assert "9000" in captured["argv"]

    def test_missing_model_raises_before_exec(self, tmp_path, monkeypatch):
        monkeypatch.setattr(cli.os, "execvp", _fail_if_called)
        args = argparse_ns(models_dir=str(tmp_path), name="nope", host="127.0.0.1", port=9000)
        with pytest.raises(FileNotFoundError):
            cli._cmd_serve(args)


class TestMain:
    def test_unknown_model_for_generate_fails_cleanly(self, tmp_path, capsys):
        rc = cli.main(["--models-dir", str(tmp_path), "generate", "nope", "--prompt", "hi"])
        assert rc == 1
        assert "local-llm convert" in capsys.readouterr().err

    def test_models_command_end_to_end(self, tmp_path, capsys):
        rc = cli.main(["--models-dir", str(tmp_path), "models"])
        assert rc == 0
        assert "no models found" in capsys.readouterr().out


def _fail_if_called(*args, **kwargs):
    raise AssertionError("should not have been called")


class _FakeTokenizer:
    def __init__(self, has_template: bool):
        self.has_template = has_template

    def apply_chat_template(self, messages, tokenize, add_generation_prompt):
        if not self.has_template:
            raise ValueError("tokenizer.chat_template is not set")
        return f"TEMPLATED({messages[0]['content']})"


def argparse_ns(**kwargs):
    import argparse

    return argparse.Namespace(**kwargs)
