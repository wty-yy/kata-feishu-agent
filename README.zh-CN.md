<div align="center">
  <h1>Kata Feishu Agent</h1>
  <p><strong>面向 Antigravity CLI（<code>agy</code>）的无头飞书（Lark）长连接桥接与分级鉴权 MCP 服务，支持多 Agent Swarm 协作、目标监督与云文档自动化</strong></p>
  <p><a href="README.md">🌎 English</a>&nbsp;&nbsp;·&nbsp;&nbsp;<strong>🇨🇳 中文</strong></p>
  <p>
    <a href="https://github.com/wty-yy/kata-portal"><img src="https://img.shields.io/badge/Kata_AI_Tool_Stack-kata--portal-2563EB?style=flat-square&logo=stackblitz&logoColor=white" alt="Kata AI Tool Stack"></a>
    <img src="https://img.shields.io/badge/OS-Linux-334155?style=flat-square&logo=linux&logoColor=white" alt="OS: Linux">
    <img src="https://img.shields.io/badge/Python-3.12%2B-3776AB?style=flat-square&logo=python&logoColor=white" alt="Python 3.12+">
    <a href="LICENSE"><img src="https://img.shields.io/badge/License-MIT-16A34A?style=flat-square" alt="License: MIT"></a>
  </p>
</div>

该仓库属于 **Kata AI Tool Stack**，提供基于 Python 3.12+ 的无头飞书（Lark）WebSocket 长连接桥接进程与作用域受限的单例共享 Streamable HTTP MCP 服务（`feishu-docs`，同时向后兼容 `stdio` 模式），不包含 Web 界面。通过飞书长连接模式（无需公网 IP 或内网穿透），可在飞书单聊、群聊与话题线程中直接驱动本地 Google Antigravity CLI（`agy`）完成代码协作、后台目标巡检与云文档安全读写。

## 架构总览

```mermaid
flowchart TD
    Feishu["飞书 / Lark 客户端 (单聊 · 群聊 · 话题线程)"]
    Bridge["feishu-agent run (WebSocket 桥接 · 编排器 · 单例 HTTP MCP :8766/mcp)"]
    Store[("SQLite WAL 存储 (会话 · 活跃回合 · 审批单 · 目标 · 审计)")]
    Agy["Antigravity CLI (agy -p / agy acp Swarm / 终端多会话 · 剥离飞书密钥)"]
    API["飞书开放平台 (消息 IM · Docx v1 · Sheets v3 · Wiki v2 · Drive v1 · OAuth)"]

    Feishu <-->|"WebSocket 长连接 (事件接收与卡片回传)"| Bridge
    Bridge <--> Store
    Bridge <-->|"无头回合 / 持久化 ACP / 媒体暂存"| Agy
    Agy <-->|"单例共享 Streamable HTTP MCP (turn_token 绑定 · 47 个工具)"| Bridge
    Bridge -->|"Schema 2.0 互动卡片 · 流式刷新 · 文档/表格/知识库/云盘/OAuth API"| API
```

## 核心特性

- **零公网 IP 长连接桥接与群全量上下文**：通过飞书 WebSocket 长连接接收 `im.message.receive_v1` 消息事件与 `card.action.trigger` 卡片回调，流式渲染 Schema 2.0 互动卡片与工具时间线，支持单聊、群聊 `@机器人`、主对话+独立子话题混合模式（`hybrid`）、仅主对话（`chat`）或全话题隔离（`thread`）群会话，以及静默缓存全群消息（配合 `im:message.group_msg`），未 `@机器人` 消息零 Token 消耗，被 `@` 时自动增量注入未读群聊上下文。
- **多 Agent Swarm 与持久化目标监督**：基于持久化 `agy acp` stdio JSON-RPC 启动原生 `/swarm` 多 Agent 协作（支持 `/swarm <任务>` 与自然语言对话调用 `start_feishu_swarm` 直接拉起），实时刷新看板并在完成后自动绘制发送协作关系图 PNG；内置跨重启自动恢复的 `/goal` 后台巡检（支持逐目标独立 `model_override`、全局 `agy.goal_model` 轻量巡检默认模型及 `GOAL_MODEL` 动态升降档）与 `/remind` 定时闹钟。
- **会话、账号与本机对话协同**：提供 `/` 交互式快捷指令面板、`/topic` 与原生 ACP `/fork` / `/rename` 话题管理、本机多账号热切换（`/account`）与配额查询（`/usage`）、上下文遥测与 `/compact` 压缩、队列合并插话（`/queue`、`/now`、`/cancel`），以及本机 `agy` / Antigravity App 对话接入与发送（`/conv`、`/resume`）。
- **单例共享 `feishu-docs` MCP 与分级写护栏**：内嵌于 `feishu-agent run` 的无状态 Streamable HTTP MCP 端点（默认 `http://127.0.0.1:8766/mcp`），供本机所有 `agy` 会话共享单一进程（零重复进程内存占用，服务重启后会话不断链；亦可通过 `install-mcp --transport stdio` 回退传统 stdio 模式）。提供 47 个工具覆盖新版云文档 Docx v1（含 Markdown 原生表格转换与插图）、电子表格 Sheets v3、知识库 Wiki v2、云盘 Drive v1（支持 `offline_access` 自动续期的用户 OAuth 2.0 及最高 200 MB 分片上传）、聊天发图及私聊管理员跨群管控（`list_managed_groups`、`get_group_policy`、`update_group_policy`、`update_group_member_role`）；工具调用强制校验当轮 `turn_token`、群 `file_scope` 与成员 RBAC 能力，高风险写操作（`propose_*`）暂存至 SQLite 并经审批卡片或 `/confirm` 原子 CAS 确认后执行。
- **按群文件访问范围、私聊全权控制台与凭据隔离**：在全局白名单（`feishu.allowed_open_ids`、`allowed_chat_ids`）基础上支持按群文件访问上限（`file_scope`：`none`、`workspace_ro`、`workspace_rw`、`unrestricted`；`allowed_paths`；`enforce_scope_for_admins`）、逐成员角色预设（`admin`、`trusted_member`、`member`、`readonly`）及 9 项细粒度能力覆盖，在 `agy` CLI、ACP Swarm 隔离、MCP 工具与斜杠命令四层强制鉴权；管理员可在私聊通过自然语言 MCP 工具或 `/`、`/group` 交互卡片统一管理全部群，或在群内通过 `/group` 与 `/role` 实时调整（群聊回合禁止通过 MCP 自我修改群策略），同时在拉起 `agy` 前自动剥离 `FEISHU_*` 与 `LARK_*` 环境变量并在上传校验中拦截 `.env`、`config.yaml`、私钥与数据库等敏感文件。

## 快速开始

运行环境需要 Python `>= 3.12`、[`uv`](https://docs.astral.sh/uv/)（或 `pip`）、本机 `agy` CLI 以及已开通机器人能力的飞书/Lark 企业自建应用。飞书开放平台权限与长连接配置顺序详见 [docs/FEISHU_SETUP.md](docs/FEISHU_SETUP.md)。

```bash
# 克隆仓库并创建独立虚拟环境
git clone https://github.com/wty-yy/kata-feishu-agent.git
cd kata-feishu-agent
uv sync --extra dev

# 从模板初始化 config.yaml、.env 与 data/，随后填入应用凭据与 allowed_open_ids
uv run feishu-agent init-config

# 将单例共享的 `feishu-docs` Streamable HTTP MCP 端点注册到本地 `agy`
# （如需传统按会话拉起的 stdio 子进程模式，可追加 `--transport stdio`）
uv run feishu-agent install-mcp --dry-run
uv run feishu-agent install-mcp

# 执行环境、配置、MCP 注册与飞书 API 连通性自检
uv run feishu-agent doctor --check-network

# 首次部署执行一次：保持长连接在线，以便在飞书后台保存长连接事件与回调配置
uv run feishu-agent handshake

# 可选：通过 OAuth 2.0 授权个人云盘 / 知识库 / 云文档访问（支持自动续期）
uv run feishu-agent auth-user

# 前台启动主服务
uv run feishu-agent run
```

### 后台常驻运行（`systemd --user`）

```bash
mkdir -p ~/.config/systemd/user
cp deploy/feishu-agent.service.example ~/.config/systemd/user/feishu-agent.service
# 如仓库不在 ~/kata-feishu-agent，请先修改 service 文件中的对应路径
systemctl --user daemon-reload
systemctl --user enable --now feishu-agent.service
journalctl --user -u feishu-agent.service -f
```

## 飞书工作流与斜杠命令

在飞书私聊、群聊或话题内直接发送文本、图片、文件或粘贴飞书文档/知识库链接即可驱动绑定工作区中的 `agy` 回合，也可使用以下斜杠命令控制会话：

| 命令 | 说明 |
| --- | --- |
| `/` · `/menu` · `/help` | 弹出交互式快捷指令面板（私聊管理员含跨群 `/group` 入口，群内含 `/group` 与 `/role` 快捷入口）或查看使用指南卡片 |
| `/status` · `/context` · `/compact` | 查看当前账号、模型、工作区与上下文 Token 占用，或立即压缩对话历史 |
| `/swarm <任务>` · `/swarm [list\|board\|graph\|posts]` | 启动持久化 ACP 多 Agent Swarm 协作（也支持直接对话通过 `start_feishu_swarm` 触发），或查看实时看板、留言板与协作关系图 |
| `/goal [间隔] <目标>` · `/remind <时间> <内容>` | 管理持久化后台目标监督（`list`、`now`、`pause`、`resume`、`interval`、`model`、`stop`）与定时提醒/唤醒 |
| `/account [账号\|default\|reset]` · `/usage [all\|账号]` | 按会话或全局热切换本机 `agy` 账号，并查询 5 小时与周限额剩余配额 |
| `/model [编号\|default\|refresh]` · `/ws` (`/cwd`) · `/doc [别名]` | 切换会话模型、白名单工作区（自动重置上下文）或默认飞书文档别名 |
| `/new` (`/reset`) · `/topic [--new\|--fork] <标题>` · `/fork` · `/rename` | 开启全新对话、新建或原生 Fork 独立 `#` 话题线程、或原地重命名话题 |
| `/group [群] [scope\|ws\|paths\|admin-scope\|member-files\|open\|context\|default\|reset]` · `/role` (`/members`) | 管理员专属交互式 Schema 2.0 卡片（私聊为跨群总览，群内为本群配置）与子命令，实时配置 `hybrid`/`chat`/`thread` 会话模式、`none`/`workspace_ro`/`workspace_rw` 文件范围、绑定工作区/路径、角色预设及单项能力开关 |
| `/conv [list\|show\|attach\|send\|detach]` · `/resume <ID>` | 查看、接入或向本机 `agy` / Antigravity App 对话及活跃 tmux 窗格发送指令 |
| `/approvals` · `/confirm <编号\|all>` · `/autoapprove` | 查看或批量执行待审批的高风险操作，或设置当前会话免审批策略（`on` / `move` / `off`） |
| `/now [指令]` · `/queue [clear]` · `/cancel [编号\|all]` | 保留上下文立即插话打断、查看或清空排队消息、或中断运行中的任务 |

## 作用域 MCP 服务总览（`feishu-docs`）

`feishu-agent run` 默认内嵌无状态 Streamable HTTP MCP 服务（`http://127.0.0.1:8766/mcp`，健康探针 `/healthz`），本机所有 `agy` 终端与无头回合复用同一进程，无需按会话重复启动 Python 子进程；同时支持独立 HTTP（`feishu-agent mcp-server --transport streamable-http`）与传统 stdio（`feishu-agent mcp-server`）模式。所有工具强制校验当轮 `turn_token` 与成员 RBAC 能力，并记录 SQLite WAL 审计日志：

| 分类 | MCP 工具 | 风险与安全策略 |
| --- | --- | --- |
| 文档与知识库只读 | `list_docs`、`resolve_doc`、`read_doc`、`get_doc_outline`、`list_wiki_spaces`、`list_wiki_nodes` | 只读查询（应用身份 / 用户 OAuth；需 `can_access_feishu_docs`） |
| 云盘只读检索 | `get_drive_root`、`list_drive_files`、`search_drive_docs` | 只读查询（用户 OAuth 2.0；需 `can_access_feishu_docs`） |
| 电子表格读写 | `get_spreadsheet_info`、`read_sheet`、`find_in_sheet`、`create_spreadsheet`、`import_file_to_sheet`、`update_spreadsheet_title`、`write_sheet`、`append_sheet_rows`、`style_sheet`、`manage_sheet_tabs`、`manage_sheet_dimensions`、`manage_sheet_filter`、`replace_in_sheet` | Sheets v3 读写，校验 `turn_token` 与 `can_access_feishu_docs` / `can_write_feishu_docs` |
| 低风险直接写入 | `append_markdown`、`upload_image_to_doc`、`send_image_to_chat`、`create_drive_folder`、`upload_file_to_drive`、`create_docx` | 校验 `turn_token`、目录白名单、图片魔数与敏感文件拦截后直接执行 |
| 高风险暂存审批 | `propose_replace_block`、`propose_delete_blocks`、`propose_move_drive_file`、`propose_delete_drive_file`、`propose_delete_sheet_tab`、`propose_delete_sheet_dimension`、`check_approval_status` | 仅暂存至 SQLite `pending_approvals`，经审批卡片或 `/confirm` 原子 CAS 确认后生效 |
| Swarm、目标与闹钟 | `start_feishu_swarm`、`start_feishu_goal`、`schedule_feishu_alarm`、`list_feishu_alarms`、`cancel_feishu_alarm` | 自然语言拉起原生 ACP Swarm 与持久化目标/闹钟调度器（支持逐任务模型覆盖与 `turn_token` 绑定） |
| 本机对话协作 | `list_local_conversations`、`read_local_conversation`、`send_to_local_conversation` | 读取本机对话记录，或以非阻塞 `tmux` / 异步方式跨会话投递消息（需 `can_use_local_conversations`） |
| 跨群策略管控 | `list_managed_groups`、`get_group_policy`、`update_group_policy`、`update_group_member_role` | 管理员跨群策略与文件范围管控（`update_*` 仅限私聊管理员回合调用，所有群聊回合硬拒绝） |

## 配置与目录结构

应用凭据存放于 `.env`（见 [.env.example](.env.example)），运行策略配置于 `config.yaml`（见 [config.example.yaml](config.example.yaml)）；密钥、本地配置、SQLite 数据库、媒体暂存与日志均通过 `.gitignore` 排除在版本库之外。

- `src/feishu_agent/cli.py`：命令行入口（`init-config`、`doctor`、`handshake`、`auth-user`、`install-mcp`、`uninstall-mcp`、`mcp-server`、`run`）。
- `src/feishu_agent/bridge/`：回合编排器（`orchestrator.py`）与斜杠命令分发器（`commands.py`）。
- `src/feishu_agent/agy/`：无头 `agy` 运行器（`runner.py`）、持久化 ACP 客户端（`acp_client.py`）、Swarm 看板采集与 Pillow 协作图渲染（`swarm.py`、`swarm_graph.py`）、Prompt 构建器、运行时遥测与本机对话发现。
- `src/feishu_agent/feishu/`：WebSocket 长连接桥接（`ws_bridge.py`）、飞书 API 客户端、Schema 2.0 互动卡片、Markdown 转 Docx 转换器、媒体下载器、云文档/电子表格/云盘/知识库服务与 OAuth 2.0 令牌管理器。
- `src/feishu_agent/mcp_server/server.py` 与 `src/feishu_agent/storage/store.py`：作用域 Streamable HTTP / stdio MCP 服务端（`EmbeddedMcpHttpServer`）、目标/闹钟调度模块（`goals.py`）与 SQLite WAL 持久化存储。
- `deploy/` 与 `docs/`：`systemd --user` 服务模板与飞书开放平台配置指南（[docs/FEISHU_SETUP.md](docs/FEISHU_SETUP.md)）。

---

属于 **Kata AI Tool Stack** — 完整工具栈与统一主面板见 [kata-portal](https://github.com/wty-yy/kata-portal)。
