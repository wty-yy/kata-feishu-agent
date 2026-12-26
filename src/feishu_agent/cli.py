"""Command-line interface for feishu-agent (run, mcp-server, doctor, handshake, install/uninstall-mcp, init-config)."""

from __future__ import annotations

import argparse
import asyncio
import json
import logging
import os
import shlex
import shutil
import signal
import subprocess
import sys
import threading
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

from feishu_agent.config import Settings, load_settings
from feishu_agent.exceptions import ConfigError, FeishuAgentError
from feishu_agent.storage.store import StateStore

logger = logging.getLogger(__name__)

CheckStatus = Literal["PASS", "WARN", "FAIL"]

_FALLBACK_CONFIG_YAML = """\
# Feishu Agent Configuration
app:
  db_path: "./data/feishu_agent.db"
  media_dir: "./data/media"
  log_level: "INFO"
  max_concurrency: 3

feishu:
  domain: "feishu"
  allowed_open_ids: []
  allow_group_at: true
  allowed_chat_ids: []
  card_update_interval_seconds: 1.2
  approval_ttl_minutes: 30

workspaces:
  default: "default"
  items:
    default:
      path: "."
      description: "Default workspace"

docs:
  default: ""
  restrict_writes_to_configured: false
  items: {}

agy:
  binary: "agy"
  mode: "accept-edits"
  sandbox: false
  dangerously_skip_permissions: true
  allow_all_local_files: true
  add_dirs: []
  model: ""
  effort: ""
  timeout_seconds: 0
  swarm_timeout_seconds: 0
  mcp_timeout_seconds: 600
  mcp_server_name: "feishu-docs"
  disable_slash_commands: true
  strip_env_prefixes:
    - "FEISHU_"
    - "LARK_"

mcp:
  embed_in_run: true
  transport: "http"
  host: "127.0.0.1"
  port: 8766
  path: "/mcp"
  stateless: true
"""

_FALLBACK_ENV_EXAMPLE = """\
# Feishu Open Platform credentials (keep secret; never commit .env)
FEISHU_APP_ID=cli_xxxxxxxxxxxxxxxx
FEISHU_APP_SECRET=xxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxx

# Optional: only needed if you also use event encryption (WebSocket mode works with empty values)
FEISHU_ENCRYPT_KEY=
FEISHU_VERIFICATION_TOKEN=

# Optional: override config.yaml path
FEISHU_AGENT_CONFIG=./config.yaml
"""


@dataclass(slots=True)
class CheckResult:
    """Result of a single `feishu-agent doctor` health check."""

    name: str
    status: CheckStatus
    detail: str


def _configure_logging(level_name: str = "INFO") -> None:
    level = getattr(logging, level_name.upper(), logging.INFO)
    logging.basicConfig(
        level=level,
        format="%(asctime)s %(levelname)-7s [%(name)s] %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
        force=True,
    )


def _find_template_file(filename: str) -> Path | None:
    repo_root = Path(__file__).resolve().parents[2]
    for base in (repo_root, Path.cwd()):
        candidate = base / filename
        if candidate.is_file():
            return candidate
    return None


def _resolve_feishu_agent_bin() -> str:
    found = shutil.which("feishu-agent")
    if found:
        return os.path.abspath(found)
    # Do NOT call .resolve() on sys.executable: in uv venvs .venv/bin/python3 is a symlink
    # to the standalone CPython install, which would escape .venv/bin/.
    venv_candidate = Path(sys.executable).parent / "feishu-agent"
    return os.path.abspath(venv_candidate)


def configure_mcp_server_timeout(
    server_name: str,
    timeout_seconds: int,
    *,
    mcp_config_path: Path | None = None,
) -> bool:
    """Persist `timeoutSeconds` for `server_name` inside `~/.gemini/config/mcp_config.json`."""
    cfg_path = (
        mcp_config_path
        if mcp_config_path is not None
        else Path("~/.gemini/config/mcp_config.json").expanduser()
    )
    if not cfg_path.is_file():
        return False
    try:
        raw = json.loads(cfg_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return False
    if not isinstance(raw, dict):
        return False
    servers = raw.get("mcpServers")
    if not isinstance(servers, dict):
        return False
    entry = servers.get(server_name)
    if not isinstance(entry, dict):
        return False
    if entry.get("timeoutSeconds") == timeout_seconds:
        return True
    entry["timeoutSeconds"] = int(timeout_seconds)
    cfg_path.write_text(json.dumps(raw, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return True


def _read_apparmor_userns_restricted() -> bool:
    sysctl_path = Path("/proc/sys/kernel/apparmor_restrict_unprivileged_userns")
    try:
        return sysctl_path.read_text(encoding="utf-8").strip() == "1"
    except OSError:
        return False


def build_install_mcp_command(
    settings: Settings,
    *,
    transport: str | None = None,
) -> list[str]:
    """Build exact `agy mcp add` command with flags placed before `<name>` as required by agy CLI."""
    effective_transport = (transport or settings.mcp.transport or "http").strip().lower()
    if effective_transport in ("http", "streamable-http"):
        return [
            settings.agy.binary,
            "mcp",
            "add",
            "--type",
            "http",
            settings.agy.mcp_server_name,
            settings.mcp.endpoint_url,
        ]

    abs_config_path = settings.config_path.resolve()
    feishu_agent_bin = _resolve_feishu_agent_bin()
    return [
        settings.agy.binary,
        "mcp",
        "add",
        "--env",
        f"FEISHU_AGENT_CONFIG={abs_config_path}",
        settings.agy.mcp_server_name,
        "--",
        feishu_agent_bin,
        "mcp-server",
    ]


def build_uninstall_mcp_command(settings: Settings) -> list[str]:
    """Build exact `agy mcp remove` command."""
    return [
        settings.agy.binary,
        "mcp",
        "remove",
        settings.agy.mcp_server_name,
    ]


# ----------------------------------------------------------------------
# Subcommand: init-config
# ----------------------------------------------------------------------
def cmd_init_config(target_dir: str, force: bool) -> int:
    dest = Path(target_dir).expanduser().resolve()
    dest.mkdir(parents=True, exist_ok=True)
    data_dir = dest / "data"
    data_dir.mkdir(parents=True, exist_ok=True)

    pairs = [
        ("config.example.yaml", dest / "config.yaml", _FALLBACK_CONFIG_YAML),
        (".env.example", dest / ".env", _FALLBACK_ENV_EXAMPLE),
    ]
    for template_name, out_path, fallback_content in pairs:
        if out_path.exists() and not force:
            print(f"[skip]   {out_path} already exists (use --force to overwrite)")
            continue
        template_file = _find_template_file(template_name)
        if template_file is not None and template_file.resolve() != out_path.resolve():
            shutil.copyfile(template_file, out_path)
        else:
            out_path.write_text(fallback_content, encoding="utf-8")
        print(f"[create] {out_path}")

    print(f"[ready]  {data_dir}")
    print(
        "\n下一步：\n"
        f"  1. 编辑 {dest / '.env'} 填入 FEISHU_APP_ID 和 FEISHU_APP_SECRET\n"
        f"  2. 编辑 {dest / 'config.yaml'} 配置工作区、文档别名与 allowed_open_ids\n"
        "  3. 运行 `feishu-agent install-mcp` 注册 MCP 工具服务\n"
        "  4. 运行 `feishu-agent doctor` 检查本地环境\n"
        "  5. 运行 `feishu-agent handshake` 完成飞书长连接首次绑定"
    )
    return 0


# ----------------------------------------------------------------------
# Subcommand: doctor
# ----------------------------------------------------------------------
def run_doctor_checks(
    config_path: str | Path | None = None,
    *,
    check_network: bool = False,
) -> list[CheckResult]:
    results: list[CheckResult] = []

    # 1. Python version
    py_ver = sys.version_info
    if (py_ver.major, py_ver.minor) >= (3, 12):
        results.append(
            CheckResult("Python", "PASS", f"{py_ver.major}.{py_ver.minor}.{py_ver.micro}")
        )
    else:
        results.append(
            CheckResult(
                "Python",
                "FAIL",
                f"{py_ver.major}.{py_ver.minor}.{py_ver.micro} (requires >= 3.12)",
            )
        )

    # 2. Config YAML validity
    settings: Settings | None = None
    try:
        settings = load_settings(config_path)
        results.append(CheckResult("Config YAML", "PASS", str(settings.config_path)))
    except ConfigError as exc:
        results.append(CheckResult("Config YAML", "FAIL", str(exc)))

    agy_binary_name = settings.agy.binary if settings is not None else "agy"
    sandbox_enabled = settings.agy.sandbox if settings is not None else False

    # 3. agy binary
    agy_bin = shutil.which(agy_binary_name)
    if agy_bin:
        results.append(CheckResult("agy binary", "PASS", agy_bin))
    else:
        results.append(
            CheckResult(
                "agy binary",
                "FAIL",
                f"'{agy_binary_name}' not found in PATH",
            )
        )

    # 4. agy usage
    if agy_bin:
        try:
            proc = subprocess.run(
                [agy_bin, "usage"],
                capture_output=True,
                text=True,
                timeout=10,
                check=False,
            )
            if proc.returncode == 0:
                first_line = (proc.stdout.strip().splitlines() or ["ok"])[0]
                results.append(CheckResult("agy usage", "PASS", first_line[:80]))
            else:
                err_line = (proc.stderr.strip() or proc.stdout.strip() or f"exit={proc.returncode}").splitlines()[0]
                results.append(CheckResult("agy usage", "WARN", err_line[:100]))
        except Exception as exc:
            results.append(CheckResult("agy usage", "WARN", f"unable to execute: {exc}"))
    else:
        results.append(CheckResult("agy usage", "WARN", "skipped (agy binary missing)"))

    # 5. bwrap sandbox & AppArmor userns compatibility
    bwrap_bin = shutil.which("bwrap")
    if not sandbox_enabled:
        results.append(
            CheckResult(
                "bwrap sandbox",
                "PASS",
                "disabled (agy.sandbox=false; unrestricted local debugging enabled)",
            )
        )
    elif bwrap_bin:
        if settings is not None and settings.agy.mode == "auto" and _read_apparmor_userns_restricted():
            results.append(
                CheckResult(
                    "bwrap sandbox",
                    "WARN",
                    f"{bwrap_bin} found, but AppArmor restricts unprivileged userns "
                    "(`--mode auto` falls back to default); set agy.sandbox=false & mode=accept-edits if needed",
                )
            )
        else:
            results.append(CheckResult("bwrap sandbox", "PASS", bwrap_bin))
    else:
        results.append(
            CheckResult(
                "bwrap sandbox",
                "FAIL",
                "bubblewrap (`bwrap`) not found in PATH while agy.sandbox=true",
            )
        )

    if settings is None:
        return results

    # 6. Workspace directories & isolation check
    if not settings.workspaces.items:
        results.append(CheckResult("Workspaces", "WARN", "no workspaces configured"))
    else:
        missing_ws: list[str] = []
        exposed_ws: list[str] = []
        base_dir = settings.base_dir.resolve()
        db_dir = settings.resolved_db_path.parent.resolve()
        for ws_name in settings.workspaces.items:
            ws_path = settings.resolve_workspace_path(ws_name)
            if not ws_path.is_dir():
                missing_ws.append(f"{ws_name} ({ws_path})")
                continue
            overlaps_base = base_dir.is_relative_to(ws_path)
            overlaps_db = db_dir.is_relative_to(ws_path) or ws_path.is_relative_to(db_dir)
            if overlaps_base or overlaps_db:
                exposed_ws.append(f"{ws_name} ({ws_path})")
        if missing_ws:
            results.append(
                CheckResult("Workspaces", "FAIL", f"missing directory: {', '.join(missing_ws)}")
            )
        else:
            results.append(
                CheckResult(
                    "Workspaces",
                    "PASS",
                    f"{len(settings.workspaces.items)} configured (default: {settings.workspaces.default})",
                )
            )
        if exposed_ws:
            results.append(
                CheckResult(
                    "Workspace isolation",
                    "WARN",
                    f"workspace overlaps config/data dir ({', '.join(exposed_ws)}); "
                    "avoid exposing .env or SQLite DB inside an agy sandbox workspace",
                )
            )
        else:
            results.append(
                CheckResult("Workspace isolation", "PASS", "workspaces isolated from .env/data dir")
            )

    # 7. Allowed senders whitelist
    if settings.feishu.allowed_open_ids:
        results.append(
            CheckResult(
                "Sender whitelist",
                "PASS",
                f"{len(settings.feishu.allowed_open_ids)} open_id(s) configured",
            )
        )
    else:
        results.append(
            CheckResult(
                "Sender whitelist",
                "WARN",
                "feishu.allowed_open_ids is empty (first-run discovery mode; messages will be denied until added)",
            )
        )

    # 8. Feishu credentials in .env / env
    if settings.secrets.is_configured:
        masked_id = settings.secrets.app_id[:8] + "..."
        results.append(CheckResult("Feishu secrets", "PASS", f"FEISHU_APP_ID={masked_id}"))
    else:
        results.append(
            CheckResult(
                "Feishu secrets",
                "FAIL",
                "FEISHU_APP_ID / FEISHU_APP_SECRET missing or still placeholder in .env",
            )
        )

    # 9. Optional live Feishu credential verification
    if check_network:
        if not settings.secrets.is_configured:
            results.append(
                CheckResult("Feishu API auth", "FAIL", "skipped because secrets are not configured")
            )
        else:
            try:
                from feishu_agent.feishu.client import LarkFeishuClient

                client = LarkFeishuClient(settings)
                info = client.verify_credentials()
                results.append(CheckResult("Feishu API auth", "PASS", str(info)))
            except Exception as exc:
                results.append(CheckResult("Feishu API auth", "FAIL", str(exc)))

    # 10. MCP registration in agy
    if agy_bin:
        try:
            proc = subprocess.run(
                [agy_bin, "mcp", "list"],
                capture_output=True,
                text=True,
                timeout=10,
                check=False,
            )
            combined = f"{proc.stdout}\n{proc.stderr}"
            if proc.returncode == 0 and settings.agy.mcp_server_name in combined:
                results.append(
                    CheckResult(
                        "MCP registration",
                        "PASS",
                        f"'{settings.agy.mcp_server_name}' registered in agy",
                    )
                )
            else:
                results.append(
                    CheckResult(
                        "MCP registration",
                        "WARN",
                        f"'{settings.agy.mcp_server_name}' not found in `agy mcp list` "
                        "(run `feishu-agent install-mcp`)",
                    )
                )
        except Exception as exc:
            results.append(CheckResult("MCP registration", "WARN", f"check failed: {exc}"))
    else:
        results.append(CheckResult("MCP registration", "WARN", "skipped (agy binary missing)"))

    # 10b. Singleton HTTP MCP endpoint reachability (when enabled or configured for HTTP)
    if settings.mcp.embed_in_run or settings.mcp.transport == "http":
        try:
            import httpx

            resp = httpx.get(settings.mcp.health_url, timeout=1.5)
            payload = resp.json() if resp.status_code == 200 else {}
            if resp.status_code == 200 and isinstance(payload, dict) and payload.get("status") == "ok":
                results.append(
                    CheckResult(
                        "MCP HTTP endpoint",
                        "PASS",
                        f"{settings.mcp.endpoint_url} reachable (singleton Streamable HTTP)",
                    )
                )
            else:
                results.append(
                    CheckResult(
                        "MCP HTTP endpoint",
                        "WARN",
                        f"{settings.mcp.health_url} returned HTTP {resp.status_code}",
                    )
                )
        except Exception:
            results.append(
                CheckResult(
                    "MCP HTTP endpoint",
                    "WARN",
                    f"{settings.mcp.endpoint_url} not reachable yet "
                    "(start `feishu-agent run` or `feishu-agent mcp-server --transport streamable-http`)",
                )
            )

    # 11. SQLite DB writability & User OAuth status
    try:
        from feishu_agent.feishu.oauth import FeishuUserAuthManager

        db_path = settings.resolved_db_path
        with StateStore(db_path) as st:
            oauth_info = FeishuUserAuthManager(settings, st).get_status()
        results.append(CheckResult("SQLite DB", "PASS", f"writable ({db_path})"))
        if oauth_info.get("authorized"):
            ref_ok = oauth_info.get("refresh_valid") or oauth_info.get("access_valid")
            status_str = "PASS" if ref_ok else "WARN"
            detail = (
                f"authorized (expires_at={oauth_info.get('expires_at')}, "
                f"refresh={'yes' if oauth_info.get('has_refresh_token') else 'no'})"
            )
            results.append(CheckResult("User OAuth", status_str, detail))
        else:
            results.append(
                CheckResult(
                    "User OAuth",
                    "WARN",
                    "not authorized (optional; run `feishu-agent auth-user` for personal Cloud Drive access)",
                )
            )
    except Exception as exc:
        results.append(CheckResult("SQLite DB", "FAIL", str(exc)))

    return results


def _format_doctor_table(results: Sequence[CheckResult]) -> str:
    name_width = max((len(r.name) for r in results), default=12)
    lines = [
        f"{'CHECK':<{name_width}}  {'STATUS':<6}  DETAIL",
        f"{'-' * name_width}  {'-' * 6}  {'-' * 40}",
    ]
    for r in results:
        lines.append(f"{r.name:<{name_width}}  {r.status:<6}  {r.detail}")
    passed = sum(1 for r in results if r.status == "PASS")
    warned = sum(1 for r in results if r.status == "WARN")
    failed = sum(1 for r in results if r.status == "FAIL")
    lines.append("")
    lines.append(f"Summary: {passed} passed, {warned} warning(s), {failed} failed")
    return "\n".join(lines)


def cmd_doctor(config_path: str | None, check_network: bool) -> int:
    results = run_doctor_checks(config_path, check_network=check_network)
    print(_format_doctor_table(results))
    has_fail = any(r.status == "FAIL" for r in results)
    return 1 if has_fail else 0


# ----------------------------------------------------------------------
# Subcommand: install-mcp / uninstall-mcp
# ----------------------------------------------------------------------
def cmd_install_mcp(
    config_path: str | None,
    dry_run: bool,
    *,
    transport: str | None = None,
) -> int:
    settings = load_settings(config_path)
    cmd = build_install_mcp_command(settings, transport=transport)
    if dry_run:
        print(f"[dry-run] {shlex.join(cmd)}")
        print(
            f"[dry-run] set mcpServers['{settings.agy.mcp_server_name}'].timeoutSeconds "
            f"= {settings.agy.mcp_timeout_seconds} in ~/.gemini/config/mcp_config.json"
        )
        return 0
    print(f"Running: {shlex.join(cmd)}")
    proc = subprocess.run(cmd, check=False)
    if proc.returncode == 0:
        updated = configure_mcp_server_timeout(
            settings.agy.mcp_server_name,
            settings.agy.mcp_timeout_seconds,
        )
        if updated:
            print(
                f"Configured MCP timeoutSeconds={settings.agy.mcp_timeout_seconds} "
                f"for '{settings.agy.mcp_server_name}' in ~/.gemini/config/mcp_config.json"
            )
    return int(proc.returncode)


def cmd_uninstall_mcp(config_path: str | None, dry_run: bool) -> int:
    settings = load_settings(config_path)
    cmd = build_uninstall_mcp_command(settings)
    if dry_run:
        print(f"[dry-run] {shlex.join(cmd)}")
        return 0
    print(f"Running: {shlex.join(cmd)}")
    proc = subprocess.run(cmd, check=False)
    return int(proc.returncode)


# ----------------------------------------------------------------------
# Subcommand: handshake / mcp-server / run
# ----------------------------------------------------------------------
def cmd_handshake(config_path: str | None) -> int:
    from feishu_agent.feishu.ws_bridge import run_handshake

    settings = load_settings(config_path)
    _configure_logging(settings.app.log_level)
    run_handshake(settings)
    return 0


def cmd_auth_user(config_path: str | None, port: int, timeout_seconds: int) -> int:
    from feishu_agent.feishu.oauth import run_local_oauth_flow

    settings = load_settings(config_path)
    _configure_logging(settings.app.log_level)
    with StateStore(settings.resolved_db_path) as store:
        token = run_local_oauth_flow(
            settings,
            store,
            port=port,
            timeout_seconds=timeout_seconds,
        )
    print(
        f"✅ User OAuth saved! expires_at={token.expires_at}, "
        f"refresh_token={'present' if token.refresh_token else 'MISSING (enable offline_access!)'}"
    )
    return 0


def cmd_mcp_server(
    config_path: str | None,
    *,
    transport: Literal["stdio", "streamable-http", "http"] = "stdio",
    host: str | None = None,
    port: int | None = None,
    path: str | None = None,
    stateful: bool = False,
) -> int:
    from feishu_agent.mcp_server.server import run_mcp_server

    settings = load_settings(config_path)
    run_mcp_server(
        settings,
        transport=transport,
        host=host,
        port=port,
        path=path,
        stateless=False if stateful else None,
    )
    return 0


def cmd_run(config_path: str | None) -> int:
    from feishu_agent.agy.prompt_builder import PromptBuilder
    from feishu_agent.agy.runner import AgyRunner
    from feishu_agent.bridge.orchestrator import BridgeOrchestrator
    from feishu_agent.feishu.client import LarkFeishuClient
    from feishu_agent.feishu.docs_service import FeishuDocService
    from feishu_agent.feishu.media import MediaManager
    from feishu_agent.feishu.oauth import FeishuUserAuthManager
    from feishu_agent.feishu.ws_bridge import FeishuWSBridge
    from feishu_agent.mcp_server.server import EmbeddedMcpHttpServer

    settings = load_settings(config_path)
    settings.require_feishu_secrets()
    _configure_logging(settings.app.log_level)

    store = StateStore(settings.resolved_db_path)
    user_auth = FeishuUserAuthManager(settings, store)
    client = LarkFeishuClient(settings, user_auth=user_auth)
    docs_service = FeishuDocService(client, settings)
    media_manager = MediaManager(client, settings.resolved_media_dir)
    agy_runner = AgyRunner(settings)
    prompt_builder = PromptBuilder(settings)
    orchestrator = BridgeOrchestrator(
        settings=settings,
        client=client,
        docs_service=docs_service,
        agy_runner=agy_runner,
        store=store,
        media_manager=media_manager,
        prompt_builder=prompt_builder,
    )

    # Run orchestrator's asyncio event loop on a dedicated background thread BEFORE
    # starting the embedded HTTP server so local-bridge routes receive a live `orch_loop`
    # with zero startup race condition, while lark_oapi.ws.Client owns the main thread's loop.
    orch_loop = asyncio.new_event_loop()
    ready_evt = threading.Event()
    orch_start_error: list[BaseException] = []

    def _run_orchestrator_loop() -> None:
        asyncio.set_event_loop(orch_loop)
        try:
            orch_loop.run_until_complete(orchestrator.start())
        except BaseException as exc:  # pragma: no cover - defensive startup guard
            orch_start_error.append(exc)
            ready_evt.set()
            orch_loop.close()
            return
        orch_loop.call_soon(ready_evt.set)
        try:
            orch_loop.run_forever()
        finally:
            orch_loop.close()

    def _shutdown_orchestrator_thread() -> None:
        if orch_loop.is_running():
            stop_fut = asyncio.run_coroutine_threadsafe(orchestrator.stop(), orch_loop)
            try:
                stop_fut.result(timeout=10.0)
            except Exception as exc:
                logger.warning("Timed out waiting for orchestrator stop: %s", exc)
            orch_loop.call_soon_threadsafe(orch_loop.stop)
        orch_thread.join(timeout=5.0)

    orch_thread = threading.Thread(
        target=_run_orchestrator_loop,
        name="feishu-agent-orchestrator",
        daemon=True,
    )
    orch_thread.start()
    if not ready_evt.wait(timeout=10.0):
        _shutdown_orchestrator_thread()
        store.close()
        raise TimeoutError("BridgeOrchestrator event loop did not become ready within 10.0s.")
    if orch_start_error:
        orch_thread.join(timeout=5.0)
        store.close()
        raise orch_start_error[0]

    mcp_http_server: EmbeddedMcpHttpServer | None = None
    if settings.mcp.embed_in_run:
        mcp_http_server = EmbeddedMcpHttpServer(
            settings,
            docs_service=docs_service,
            store=store,
            orchestrator=orchestrator,
            orchestrator_loop=orch_loop,
        )
        try:
            mcp_http_server.start()
        except Exception:
            _shutdown_orchestrator_thread()
            store.close()
            raise
        logger.info(
            "Embedded singleton Streamable HTTP MCP server listening on %s (stateless=%s)",
            mcp_http_server.endpoint_url,
            settings.mcp.stateless,
        )

    ws_bridge = FeishuWSBridge(
        settings=settings,
        on_message=orchestrator.submit_message_threadsafe,
        on_card_action=orchestrator.handle_card_action_sync,
    )

    def _handle_signal(signum: int, _frame: object) -> None:
        sig_name = signal.Signals(signum).name
        logger.info("Received %s, shutting down feishu-agent...", sig_name)
        raise KeyboardInterrupt

    prev_sigint = signal.getsignal(signal.SIGINT)
    prev_sigterm = signal.getsignal(signal.SIGTERM)
    signal.signal(signal.SIGINT, _handle_signal)
    signal.signal(signal.SIGTERM, _handle_signal)

    logger.info(
        "feishu-agent starting (config=%s, default_workspace=%s, default_doc=%s)",
        settings.config_path,
        settings.workspaces.default,
        settings.docs.default or "(none)",
    )
    try:
        ws_bridge.start()
    except KeyboardInterrupt:
        logger.info("WebSocket bridge interrupted; cleaning up...")
    finally:
        signal.signal(signal.SIGINT, prev_sigint)
        signal.signal(signal.SIGTERM, prev_sigterm)
        if mcp_http_server is not None:
            mcp_http_server.stop()
        _shutdown_orchestrator_thread()
        store.close()
        logger.info("feishu-agent stopped cleanly.")

    return 0


# ----------------------------------------------------------------------
# Argument parser & entrypoint
# ----------------------------------------------------------------------
def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="feishu-agent",
        description="Feishu WebSocket bridge and scoped MCP server for Antigravity CLI (agy).",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_init = sub.add_parser(
        "init-config",
        help="Initialize config.yaml, .env, and data/ from templates.",
    )
    p_init.add_argument(
        "--dir",
        default=".",
        help="Target directory for config.yaml, .env, and data/ (default: current directory).",
    )
    p_init.add_argument(
        "--force",
        action="store_true",
        help="Overwrite existing config.yaml / .env files.",
    )

    p_doc = sub.add_parser(
        "doctor",
        help="Check Python, agy, bwrap, config, workspaces, secrets, MCP, and SQLite health.",
    )
    p_doc.add_argument(
        "--config",
        default=None,
        help="Path to config.yaml (defaults to FEISHU_AGENT_CONFIG or ./config.yaml).",
    )
    p_doc.add_argument(
        "--check-network",
        action="store_true",
        help="Also verify Feishu API credentials over the network.",
    )

    p_hs = sub.add_parser(
        "handshake",
        help="Open a minimal Feishu WebSocket connection so you can save Long Connection mode.",
    )
    p_hs.add_argument("--config", default=None, help="Path to config.yaml.")

    p_auth = sub.add_parser(
        "auth-user",
        help="Authorize personal Feishu Cloud Drive/Wiki/Docs access via OAuth 2.0 (with offline_access).",
    )
    p_auth.add_argument("--config", default=None, help="Path to config.yaml.")
    p_auth.add_argument("--port", type=int, default=8765, help="Local callback port (default: 8765).")
    p_auth.add_argument(
        "--timeout",
        type=int,
        default=300,
        help="Seconds to wait for OAuth callback (default: 300).",
    )

    p_imcp = sub.add_parser(
        "install-mcp",
        help="Register feishu-docs MCP server (shared Streamable HTTP or legacy stdio) with local agy CLI.",
    )
    p_imcp.add_argument("--config", default=None, help="Path to config.yaml.")
    p_imcp.add_argument(
        "--transport",
        choices=("http", "stdio"),
        default=None,
        help="Override MCP transport registration ('http' for singleton Streamable HTTP, 'stdio' for per-session subprocess).",
    )
    p_imcp.add_argument(
        "--dry-run",
        action="store_true",
        help="Print the exact `agy mcp add` command without executing it.",
    )

    p_umcp = sub.add_parser(
        "uninstall-mcp",
        help="Remove feishu-docs MCP server registration from local agy CLI.",
    )
    p_umcp.add_argument("--config", default=None, help="Path to config.yaml.")
    p_umcp.add_argument(
        "--dry-run",
        action="store_true",
        help="Print the exact `agy mcp remove` command without executing it.",
    )

    p_mcp = sub.add_parser(
        "mcp-server",
        help="Run the scoped Feishu Docx/Wiki MCP server (stdio or standalone Streamable HTTP).",
    )
    p_mcp.add_argument("--config", default=None, help="Path to config.yaml.")
    p_mcp.add_argument(
        "--transport",
        choices=("stdio", "streamable-http", "http"),
        default="stdio",
        help="MCP transport mode (default: stdio).",
    )
    p_mcp.add_argument("--host", default=None, help="Bind host for Streamable HTTP mode.")
    p_mcp.add_argument("--port", type=int, default=None, help="Bind port for Streamable HTTP mode.")
    p_mcp.add_argument("--path", default=None, help="HTTP endpoint path for Streamable HTTP mode.")
    p_mcp.add_argument(
        "--stateful",
        action="store_true",
        help="Use stateful Streamable HTTP sessions instead of stateless mode.",
    )

    p_run = sub.add_parser(
        "run",
        help="Run the Feishu WebSocket bridge and Antigravity turn orchestrator.",
    )
    p_run.add_argument("--config", default=None, help="Path to config.yaml.")

    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    try:
        if args.command == "init-config":
            return cmd_init_config(args.dir, args.force)
        if args.command == "doctor":
            return cmd_doctor(args.config, args.check_network)
        if args.command == "handshake":
            return cmd_handshake(args.config)
        if args.command == "auth-user":
            return cmd_auth_user(args.config, args.port, args.timeout)
        if args.command == "install-mcp":
            return cmd_install_mcp(args.config, args.dry_run, transport=args.transport)
        if args.command == "uninstall-mcp":
            return cmd_uninstall_mcp(args.config, args.dry_run)
        if args.command == "mcp-server":
            return cmd_mcp_server(
                args.config,
                transport=args.transport,
                host=args.host,
                port=args.port,
                path=args.path,
                stateful=args.stateful,
            )
        if args.command == "run":
            return cmd_run(args.config)
    except FeishuAgentError as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1
    except Exception as exc:
        print(f"Unexpected error: {exc}", file=sys.stderr)
        if os.environ.get("FEISHU_AGENT_DEBUG"):
            raise
        return 1

    return 0


if __name__ == "__main__":
    sys.exit(main())
