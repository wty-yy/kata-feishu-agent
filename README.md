<div align="center">
  <h1>Kata Feishu Agent</h1>
  <p><strong>Headless Feishu (Lark) WebSocket bridge and scoped MCP server for orchestrating local Antigravity CLI (<code>agy</code>) sessions, multi-agent Swarms, and Cloud Docs</strong></p>
  <p><strong>🌎 English</strong>&nbsp;&nbsp;·&nbsp;&nbsp;<a href="README.zh-CN.md">🇨🇳 中文</a></p>
  <p>
    <a href="https://github.com/wty-yy/kata-portal"><img src="https://img.shields.io/badge/Kata_AI_Tool_Stack-kata--portal-2563EB?style=flat-square&logo=stackblitz&logoColor=white" alt="Kata AI Tool Stack"></a>
    <img src="https://img.shields.io/badge/OS-Linux-334155?style=flat-square&logo=linux&logoColor=white" alt="OS: Linux">
    <img src="https://img.shields.io/badge/Python-3.12%2B-3776AB?style=flat-square&logo=python&logoColor=white" alt="Python 3.12+">
    <a href="LICENSE"><img src="https://img.shields.io/badge/License-MIT-16A34A?style=flat-square" alt="License: MIT"></a>
  </p>
</div>

Part of the **Kata AI Tool Stack**, this repository provides a headless Python 3.12+ Feishu/Lark WebSocket bridge and a scoped singleton Streamable HTTP MCP server (`feishu-docs`, with legacy `stdio` fallback) with no web UI. It connects Feishu private chats, group chats, and topic threads directly to local Google Antigravity CLI (`agy`) sessions over Feishu Long Connection without requiring a public IP or reverse tunnel.

## Architecture

```mermaid
flowchart TD
    Feishu["Feishu / Lark App (Private · Group · Topic Threads)"]
    Bridge["feishu-agent run (WebSocket Bridge · Orchestrator · Singleton HTTP MCP :8766/mcp)"]
    Store[("SQLite WAL Store (Sessions · Turns · Approvals · Goals · Audit)")]
    Agy["Antigravity CLI (agy -p / agy acp Swarm / Interactive Terminals · Stripped Env)"]
    API["Feishu Open Platform (IM · Docx v1 · Sheets v3 · Wiki v2 · Drive v1 · OAuth)"]

    Feishu <-->|"WebSocket Long Connection (Events & Card Actions)"| Bridge
    Bridge <--> Store
    Bridge <-->|"Headless Turn / Persistent ACP / Media Staging"| Agy
    Agy <-->|"Shared Streamable HTTP MCP (turn_token Scoped · 47 Tools)"| Bridge
    Bridge -->|"Schema 2.0 Cards · Streaming · Docx/Sheets/Wiki/Drive/OAuth APIs"| API
```

## Features

- **Zero-public-IP WebSocket bridge & group full-context**: Receives `im.message.receive_v1` events and `card.action.trigger` callbacks over Feishu Long Connection, renders streaming Schema 2.0 interactive cards with live tool timelines, and supports P2P chats, group `@` mentions, hybrid main-chat + independent sub-topic (`hybrid`), shared-chat (`chat`), or thread-isolated (`thread`) group sessions, and silent full-group message caching (via `im:message.group_msg`) with zero-token non-`@bot` capture and incremental unseen context injection on `@bot`.
- **Multi-agent Swarm & persistent Goal supervision**: Launches native `/swarm` sessions (via `/swarm <task>` or conversational MCP `start_feishu_swarm`) over persistent `agy acp` stdio JSON-RPC with live board updates and rendered collaboration graph PNGs, plus restart-resilient `/goal` check-ins (supporting per-goal `model_override`, global `agy.goal_model` defaults, and dynamic `GOAL_MODEL` switching) and `/remind` scheduled alarms.
- **Session, account & local conversation control**: Supports interactive `/` command palette cards, `/topic` and native ACP `/fork` / `/rename`, multi-account hot switching (`/account`) and quota inspection (`/usage`), context telemetry and `/compact`, queue steering (`/queue`, `/now`, `/cancel`), and local `agy` / Antigravity App conversation attach/send (`/conv`, `/resume`).
- **Scoped singleton `feishu-docs` MCP server & tiered guardrails**: Exposes 47 MCP tools over a shared stateless Streamable HTTP endpoint (`http://127.0.0.1:8766/mcp`, embedded inside `feishu-agent run` so all local `agy` sessions share one process with zero per-session spawn overhead; legacy `stdio` mode remains available via `install-mcp --transport stdio`). Covers Docx v1 (including native Markdown-to-Docx tables and image uploads), Sheets v3, Wiki v2, Cloud Drive v1 (User OAuth 2.0 with `offline_access` auto-refresh and chunked uploads up to 200 MB), IM image replies, and P2P-admin cross-group policy control (`list_managed_groups`, `get_group_policy`, `update_group_policy`, `update_group_member_role`). Tool calls enforce per-turn `turn_token`, per-group `file_scope`, and per-member RBAC checks, while high-risk edits (`propose_*`) require atomic SQLite CAS confirmation via interactive approval cards or `/confirm`.
- **Per-group file scope, P2P admin control plane & credential isolation**: Combines global whitelisting (`feishu.allowed_open_ids`, `allowed_chat_ids`) with per-group file access ceilings (`file_scope`: `none`, `workspace_ro`, `workspace_rw`, `unrestricted`; `allowed_paths`; `enforce_scope_for_admins`), role presets (`admin`, `trusted_member`, `member`, `readonly`), and 9 fine-grained capability overrides enforced across the `agy` CLI layer, ACP Swarm guardrails, MCP tools, and slash commands; admins manage all groups live from P2P private chat (via natural-language MCP tools or interactive `/` and `/group` Schema 2.0 cards) or inside a group via `/group` and `/role` (group turns can never self-modify group policies via MCP), while `FEISHU_*` / `LARK_*` env vars are stripped before spawning `agy` and sensitive local files (`.env`, `config.yaml`, private keys, SQLite DBs) are blocked from uploads.

## Quick Start

Requires Python `>= 3.12`, [`uv`](https://docs.astral.sh/uv/) (or `pip`), local `agy` CLI, and a Feishu/Lark custom app with Bot capability enabled. For step-by-step Feishu Open Platform permissions and Long Connection order, see [docs/FEISHU_SETUP.md](docs/FEISHU_SETUP.md).

```bash
# Clone the repository and create a fresh virtual environment
git clone https://github.com/wty-yy/kata-feishu-agent.git
cd kata-feishu-agent
uv sync --extra dev

# Initialize config.yaml, .env, and data/ from templates, then fill credentials and allowed_open_ids
uv run feishu-agent init-config

# Register the shared singleton `feishu-docs` Streamable HTTP MCP server into local `agy`
# (pass `--transport stdio` if you prefer legacy per-session stdio subprocesses)
uv run feishu-agent install-mcp --dry-run
uv run feishu-agent install-mcp

# Verify environment, config, MCP registration, and Feishu API connectivity
uv run feishu-agent doctor --check-network

# First-time only: hold open a WebSocket session while saving Long Connection in Feishu Open Platform
uv run feishu-agent handshake

# Optional: authorize personal Cloud Drive / Wiki / Docs access via OAuth 2.0 (auto-refreshing)
uv run feishu-agent auth-user

# Start the bridge in the foreground
uv run feishu-agent run
```

### Background Service (`systemd --user`)

```bash
mkdir -p ~/.config/systemd/user
cp deploy/feishu-agent.service.example ~/.config/systemd/user/feishu-agent.service
# Update paths in ~/.config/systemd/user/feishu-agent.service if not installed at ~/kata-feishu-agent
systemctl --user daemon-reload
systemctl --user enable --now feishu-agent.service
journalctl --user -u feishu-agent.service -f
```

## Feishu Workflow & Slash Commands

Send any message (with optional image/file attachments or pasted Feishu Docx/Wiki URLs) to run an `agy` turn in the bound workspace, or invoke slash commands directly in chat:

| Command | Description |
| --- | --- |
| `/` · `/menu` · `/help` | Open the interactive command palette card (with quick `/group` cross-group management in P2P and `/group` & `/role` buttons in groups) or display the command guide |
| `/status` · `/context` · `/compact` | Inspect active account/model/workspace/context token occupancy, or compact conversation history |
| `/swarm <task>` · `/swarm [list\|board\|graph\|posts]` | Launch a persistent ACP multi-agent Swarm (or trigger conversationally via `start_feishu_swarm`), or inspect live boards, feeds, and collaboration graphs |
| `/goal [interval] <goal>` · `/remind <time> <text>` | Manage persistent background Goal supervision (`list`, `now`, `pause`, `resume`, `interval`, `model`, `stop`) or timed alarms |
| `/account [name\|default\|reset]` · `/usage [all\|name]` | Hot-switch local `agy` accounts per chat or globally, and inspect 5-hour / weekly quota usage |
| `/model [id\|default\|refresh]` · `/ws` (`/cwd`) · `/doc [alias]` | Switch session model, whitelisted workspace (resets conversation), or default Feishu document alias |
| `/new` (`/reset`) · `/topic [--new\|--fork] <title>` · `/fork` · `/rename` | Start a clean session, create/fork isolated `#` topic threads, or rename topics in place |
| `/group [chat] [scope\|ws\|paths\|admin-scope\|member-files\|open\|context\|default\|reset]` · `/role` (`/members`) | Admin-only interactive Schema 2.0 cards (cross-group overview in P2P, per-group in group chats) and subcommands for `hybrid`/`chat`/`thread` session modes, `none`/`workspace_ro`/`workspace_rw` file scope, bound workspace/paths, role presets, and capability toggles |
| `/conv [list\|show\|attach\|send\|detach]` · `/resume <id>` | Inspect, attach to, or message local `agy` / Antigravity App conversations and live tmux panes |
| `/approvals` · `/confirm <id\|all>` · `/autoapprove` | Review or batch-execute staged high-risk approvals, or configure per-chat auto-approval (`on` / `move` / `off`) |
| `/now [text]` · `/queue [clear]` · `/cancel [id\|all]` | Interrupt and steer a running turn, inspect/clear queued follow-ups, or abort active work |

## Scoped MCP Server Overview (`feishu-docs`)

`feishu-agent run` embeds the stateless Streamable HTTP MCP endpoint (`http://127.0.0.1:8766/mcp`, health probe at `/healthz`) so all local `agy` sessions share a single server process without per-session RAM overhead. Standalone HTTP (`feishu-agent mcp-server --transport streamable-http`) and legacy stdio (`feishu-agent mcp-server`) modes are also supported. All tools enforce per-turn `turn_token` and per-member RBAC capability checks plus SQLite WAL audit logging:

| Category | MCP Tools | Risk / Policy |
| --- | --- | --- |
| Docs & Wiki Read | `list_docs`, `resolve_doc`, `read_doc`, `get_doc_outline`, `list_wiki_spaces`, `list_wiki_nodes` | Read-only (Tenant / User OAuth; requires `can_access_feishu_docs`) |
| Cloud Drive Read | `get_drive_root`, `list_drive_files`, `search_drive_docs` | Read-only (User OAuth 2.0; requires `can_access_feishu_docs`) |
| Sheets Read & Direct Write | `get_spreadsheet_info`, `read_sheet`, `find_in_sheet`, `create_spreadsheet`, `import_file_to_sheet`, `update_spreadsheet_title`, `write_sheet`, `append_sheet_rows`, `style_sheet`, `manage_sheet_tabs`, `manage_sheet_dimensions`, `manage_sheet_filter`, `replace_in_sheet` | Sheets v3 read/write with `turn_token` and `can_access_feishu_docs` / `can_write_feishu_docs` |
| Low-Risk Direct Write | `append_markdown`, `upload_image_to_doc`, `send_image_to_chat`, `create_drive_folder`, `upload_file_to_drive`, `create_docx` | Direct write with `turn_token`, path allowlist, magic-byte & sensitive-file checks |
| High-Risk Staged Write | `propose_replace_block`, `propose_delete_blocks`, `propose_move_drive_file`, `propose_delete_drive_file`, `propose_delete_sheet_tab`, `propose_delete_sheet_dimension`, `check_approval_status` | Staged in SQLite `pending_approvals`; executes via atomic CAS after card button or `/confirm` |
| Swarm, Goals & Alarms | `start_feishu_swarm`, `start_feishu_goal`, `schedule_feishu_alarm`, `list_feishu_alarms`, `cancel_feishu_alarm` | Conversational native ACP Swarm launch & persistent Goal/Alarm scheduler with per-task model overrides and `turn_token` binding |
| Local Conversations | `list_local_conversations`, `read_local_conversation`, `send_to_local_conversation` | Inspect local transcripts or deliver non-blocking `tmux` / async cross-session prompts (requires `can_use_local_conversations`) |
| Group Control Plane | `list_managed_groups`, `get_group_policy`, `update_group_policy`, `update_group_member_role` | Admin-only cross-group policy & file-scope management (`update_*` strictly restricted to P2P admin turns; denied on all group turns) |

## Configuration & Layout

Configure credentials in `.env` (see [.env.example](.env.example)) and runtime policies in `config.yaml` (see [config.example.yaml](config.example.yaml)). Secrets, local configs, SQLite databases, downloaded turn media, and logs stay outside Git via `.gitignore`.

- `src/feishu_agent/cli.py`: CLI entry point (`init-config`, `doctor`, `handshake`, `auth-user`, `install-mcp`, `uninstall-mcp`, `mcp-server`, `run`).
- `src/feishu_agent/bridge/`: Turn orchestrator (`orchestrator.py`) and slash command dispatcher (`commands.py`).
- `src/feishu_agent/agy/`: Headless `agy` runner (`runner.py`), persistent ACP client (`acp_client.py`), Swarm inspector & Pillow graph renderer (`swarm.py`, `swarm_graph.py`), prompt builder, runtime telemetry, and local conversation discovery.
- `src/feishu_agent/feishu/`: WebSocket bridge (`ws_bridge.py`), Feishu API client, Schema 2.0 interactive cards, Markdown-to-Docx converter, media manager, Docx/Sheets/Drive/Wiki services, and OAuth 2.0 token manager.
- `src/feishu_agent/mcp_server/server.py` & `src/feishu_agent/storage/store.py`: Scoped Streamable HTTP / stdio MCP server (`EmbeddedMcpHttpServer`), Goal/Alarm scheduler (`goals.py`), and SQLite WAL persistence.
- `deploy/` & `docs/`: Example `systemd --user` unit and Feishu Open Platform setup guide ([docs/FEISHU_SETUP.md](docs/FEISHU_SETUP.md)).

---

Part of the **Kata AI Tool Stack** — see the unified portal [kata-portal](https://github.com/wty-yy/kata-portal) for the full suite.
