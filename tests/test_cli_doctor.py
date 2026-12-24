"""Unit tests for CLI subcommands: init-config, doctor, install-mcp, uninstall-mcp."""

from __future__ import annotations

import subprocess
from pathlib import Path

import pytest

from feishu_agent import cli


def _write_valid_project(base: Path, *, with_secrets: bool = True, sandbox: bool = True) -> Path:
    ws = base / "workspace"
    ws.mkdir(exist_ok=True)
    cfg = base / "config.yaml"
    cfg.write_text(
        f"""
app:
  db_path: "./data/feishu_agent.db"
  media_dir: "./data/media"
feishu:
  domain: "feishu"
  allowed_open_ids: ["ou_owner_1"]
workspaces:
  default: "demo"
  items:
    demo:
      path: "{ws}"
      description: "Demo"
docs:
  default: "diary"
  items:
    diary:
      target: "https://example.feishu.cn/docx/doxcn123"
agy:
  binary: "agy"
  mode: "{"auto" if sandbox else "accept-edits"}"
  sandbox: {"true" if sandbox else "false"}
  mcp_server_name: "feishu-docs"
""",
        encoding="utf-8",
    )
    env_file = base / ".env"
    if with_secrets:
        env_file.write_text(
            "FEISHU_APP_ID=cli_real_app_123\nFEISHU_APP_SECRET=sec_real_secret_456\n",
            encoding="utf-8",
        )
    else:
        env_file.write_text(
            "FEISHU_APP_ID=cli_xxxxxxxxxxxxxxxx\nFEISHU_APP_SECRET=xxxxxxxxxxxxxxxx\n",
            encoding="utf-8",
        )
    return cfg


class TestInitConfig:
    def test_init_config_creates_files_and_respects_force(
        self,
        tmp_path: Path,
        capsys: pytest.CaptureFixture[str],
    ) -> None:
        rc = cli.main(["init-config", "--dir", str(tmp_path)])
        assert rc == 0
        cfg_file = tmp_path / "config.yaml"
        env_file = tmp_path / ".env"
        assert cfg_file.is_file()
        assert env_file.is_file()
        assert (tmp_path / "data").is_dir()

        # Modify config.yaml and re-run without --force -> must NOT overwrite
        cfg_file.write_text("# custom content\n", encoding="utf-8")
        rc2 = cli.main(["init-config", "--dir", str(tmp_path)])
        assert rc2 == 0
        assert cfg_file.read_text(encoding="utf-8") == "# custom content\n"
        assert "[skip]" in capsys.readouterr().out

        # Re-run with --force -> overwrites cleanly
        rc3 = cli.main(["init-config", "--dir", str(tmp_path), "--force"])
        assert rc3 == 0
        assert "# custom content" not in cfg_file.read_text(encoding="utf-8")


class TestDoctor:
    def test_doctor_passes_when_environment_healthy(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
        capsys: pytest.CaptureFixture[str],
    ) -> None:
        monkeypatch.delenv("FEISHU_APP_ID", raising=False)
        monkeypatch.delenv("FEISHU_APP_SECRET", raising=False)
        cfg = _write_valid_project(tmp_path, with_secrets=True)

        def _fake_which(name: str) -> str | None:
            if name == "agy":
                return "/usr/local/bin/agy"
            if name == "bwrap":
                return "/usr/bin/bwrap"
            return None

        def _fake_run(cmd: list[str], **kwargs: object) -> subprocess.CompletedProcess[str]:
            if cmd[1:] == ["usage"]:
                return subprocess.CompletedProcess(cmd, 0, stdout="Quota OK\n", stderr="")
            if cmd[1:] == ["mcp", "list"]:
                return subprocess.CompletedProcess(cmd, 0, stdout="feishu-docs (stdio)\n", stderr="")
            return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")

        monkeypatch.setattr(cli.shutil, "which", _fake_which)
        monkeypatch.setattr(cli.subprocess, "run", _fake_run)

        rc = cli.main(["doctor", "--config", str(cfg)])
        out = capsys.readouterr().out
        assert rc == 0
        assert "PASS" in out
        assert "0 failed" in out
        assert "feishu-docs" in out

    def test_doctor_fails_on_missing_secrets_or_bwrap(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
        capsys: pytest.CaptureFixture[str],
    ) -> None:
        monkeypatch.delenv("FEISHU_APP_ID", raising=False)
        monkeypatch.delenv("FEISHU_APP_SECRET", raising=False)
        cfg = _write_valid_project(tmp_path, with_secrets=False, sandbox=True)

        monkeypatch.setattr(
            cli.shutil,
            "which",
            lambda name: "/usr/local/bin/agy" if name == "agy" else None,
        )
        monkeypatch.setattr(
            cli.subprocess,
            "run",
            lambda cmd, **kwargs: subprocess.CompletedProcess(cmd, 0, stdout="", stderr=""),
        )

        rc = cli.main(["doctor", "--config", str(cfg)])
        out = capsys.readouterr().out
        assert rc == 1
        assert "FAIL" in out
        assert "bwrap sandbox" in out
        assert "Feishu secrets" in out


class TestInstallAndUninstallMcp:
    def test_install_and_uninstall_mcp_dry_run(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
        capsys: pytest.CaptureFixture[str],
    ) -> None:
        cfg = _write_valid_project(tmp_path)
        called = False

        def _fail_if_called(*args: object, **kwargs: object) -> None:
            nonlocal called
            called = True
            raise AssertionError("subprocess.run must not be called during --dry-run")

        monkeypatch.setattr(cli.subprocess, "run", _fail_if_called)

        rc_install = cli.main(["install-mcp", "--config", str(cfg), "--dry-run"])
        out_install = capsys.readouterr().out
        assert rc_install == 0
        assert called is False
        assert "[dry-run]" in out_install
        assert "--type http" in out_install
        assert "http://127.0.0.1:8766/mcp" in out_install
        # Verify `--type http` comes before `<name>` as required by `agy mcp add`
        assert out_install.index("--type") < out_install.index("feishu-docs")

        # Legacy per-session stdio registration remains supported via `--transport stdio`
        rc_install_stdio = cli.main(
            ["install-mcp", "--config", str(cfg), "--transport", "stdio", "--dry-run"]
        )
        out_stdio = capsys.readouterr().out
        assert rc_install_stdio == 0
        assert "[dry-run]" in out_stdio
        assert f"FEISHU_AGENT_CONFIG={cfg.resolve()}" in out_stdio
        # Verify `--env` comes before `<name>` as required by `agy mcp add`
        assert out_stdio.index("--env") < out_stdio.index("feishu-docs")
        assert "mcp-server" in out_stdio

        rc_uninstall = cli.main(["uninstall-mcp", "--config", str(cfg), "--dry-run"])
        out_uninstall = capsys.readouterr().out
        assert rc_uninstall == 0
        assert "agy mcp remove feishu-docs" in out_uninstall

    def test_resolve_feishu_agent_bin_preserves_venv_symlink_dir(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        # Simulate uv venv layout where .venv/bin/python3 symlinks to a standalone CPython binary
        real_py_dir = tmp_path / "uv_python" / "bin"
        real_py_dir.mkdir(parents=True)
        real_py = real_py_dir / "python3.13"
        real_py.write_text("#!/bin/sh\n", encoding="utf-8")

        venv_bin = tmp_path / "project" / ".venv" / "bin"
        venv_bin.mkdir(parents=True)
        venv_py = venv_bin / "python3"
        venv_py.symlink_to(real_py)

        monkeypatch.setattr(cli.shutil, "which", lambda _name: None)
        monkeypatch.setattr(cli.sys, "executable", str(venv_py))

        resolved = cli._resolve_feishu_agent_bin()
        assert resolved == str(venv_bin / "feishu-agent")
        assert "uv_python" not in resolved

    def test_doctor_warns_when_workspace_exposes_config_or_db_dir(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        monkeypatch.delenv("FEISHU_APP_ID", raising=False)
        monkeypatch.delenv("FEISHU_APP_SECRET", raising=False)

        cfg = tmp_path / "config.yaml"
        cfg.write_text(
            f"""
app:
  db_path: "./data/feishu_agent.db"
  media_dir: "./data/media"
feishu:
  domain: "feishu"
  allowed_open_ids: ["ou_owner_1"]
workspaces:
  default: "unsafe_root"
  items:
    unsafe_root:
      path: "{tmp_path}"
      description: "Overlaps .env and data/"
docs:
  default: ""
  items: {{}}
agy:
  binary: "agy"
  sandbox: true
""",
            encoding="utf-8",
        )
        (tmp_path / ".env").write_text(
            "FEISHU_APP_ID=cli_real_123\nFEISHU_APP_SECRET=sec_real_456\n",
            encoding="utf-8",
        )

        monkeypatch.setattr(
            cli.shutil,
            "which",
            lambda name: f"/usr/bin/{name}" if name in ("agy", "bwrap") else None,
        )
        monkeypatch.setattr(
            cli.subprocess,
            "run",
            lambda cmd, **kwargs: subprocess.CompletedProcess(cmd, 0, stdout="feishu-docs\n", stderr=""),
        )

        checks = cli.run_doctor_checks(cfg)
        isolation = next(c for c in checks if c.name == "Workspace isolation")
        assert isolation.status == "WARN"
        assert "unsafe_root" in isolation.detail

    def test_configure_mcp_server_timeout_and_sandbox_disabled_doctor(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        import json

        mcp_cfg = tmp_path / "mcp_config.json"
        mcp_cfg.write_text(
            json.dumps(
                {
                    "mcpServers": {
                        "feishu-docs": {"command": "/bin/feishu-agent", "args": ["mcp-server"]},
                        "other": {"command": "/bin/other"},
                    }
                }
            ),
            encoding="utf-8",
        )
        assert cli.configure_mcp_server_timeout("feishu-docs", 600, mcp_config_path=mcp_cfg) is True
        saved = json.loads(mcp_cfg.read_text(encoding="utf-8"))
        assert saved["mcpServers"]["feishu-docs"]["timeoutSeconds"] == 600
        assert "timeoutSeconds" not in saved["mcpServers"]["other"]

        cfg = _write_valid_project(tmp_path, with_secrets=True, sandbox=False)
        monkeypatch.setattr(
            cli.shutil,
            "which",
            lambda name: "/usr/bin/agy" if name == "agy" else None,
        )
        monkeypatch.setattr(
            cli.subprocess,
            "run",
            lambda cmd, **kwargs: subprocess.CompletedProcess(cmd, 0, stdout="feishu-docs\n", stderr=""),
        )
        checks = cli.run_doctor_checks(cfg)
        bwrap_check = next(c for c in checks if c.name == "bwrap sandbox")
        assert bwrap_check.status == "PASS"
        assert "agy.sandbox=false" in bwrap_check.detail

        # When sandbox=true + mode=auto + AppArmor userns=1, doctor emits a helpful WARN
        sub_dir = tmp_path / "sub"
        sub_dir.mkdir()
        cfg_auto = _write_valid_project(sub_dir, with_secrets=True, sandbox=True)
        monkeypatch.setattr(
            cli.shutil,
            "which",
            lambda name: f"/usr/bin/{name}" if name in ("agy", "bwrap") else None,
        )
        monkeypatch.setattr(cli, "_read_apparmor_userns_restricted", lambda: True)
        checks_auto = cli.run_doctor_checks(cfg_auto)
        bwrap_warn = next(c for c in checks_auto if c.name == "bwrap sandbox")
        assert bwrap_warn.status == "WARN"
        assert "AppArmor" in bwrap_warn.detail

    def test_doctor_checks_singleton_mcp_http_endpoint(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        from feishu_agent.config import load_settings
        from feishu_agent.mcp_server import EmbeddedMcpHttpServer
        from tests.test_mcp_server import FakeDocsService

        monkeypatch.delenv("FEISHU_APP_ID", raising=False)
        monkeypatch.delenv("FEISHU_APP_SECRET", raising=False)
        cfg = _write_valid_project(tmp_path, with_secrets=True, sandbox=False)
        monkeypatch.setattr(
            cli.shutil,
            "which",
            lambda name: "/usr/bin/agy" if name == "agy" else None,
        )
        monkeypatch.setattr(
            cli.subprocess,
            "run",
            lambda cmd, **kwargs: subprocess.CompletedProcess(
                cmd, 0, stdout="feishu-docs http enabled\n", stderr=""
            ),
        )

        # Start an ephemeral singleton HTTP MCP server on port 0, then point config.yaml at its port
        base_settings = load_settings(cfg)
        with EmbeddedMcpHttpServer(
            base_settings,
            docs_service=FakeDocsService(base_settings),
            host="127.0.0.1",
            port=0,
        ) as srv:
            cfg.write_text(
                cfg.read_text(encoding="utf-8")
                + f"\nmcp:\n  embed_in_run: true\n  host: '127.0.0.1'\n  port: {srv.bound_port}\n",
                encoding="utf-8",
            )
            checks_live = cli.run_doctor_checks(cfg)
            http_live = next(c for c in checks_live if c.name == "MCP HTTP endpoint")
            assert http_live.status == "PASS"
            assert str(srv.bound_port) in http_live.detail

        # Once stopped, doctor reports WARN (non-fatal)
        checks_down = cli.run_doctor_checks(cfg)
        http_down = next(c for c in checks_down if c.name == "MCP HTTP endpoint")
        assert http_down.status == "WARN"
        assert "not reachable" in http_down.detail
