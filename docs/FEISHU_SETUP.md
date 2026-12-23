# 飞书开放平台配置指南（Feishu Open Platform Setup）

本文档提供从零搭建 **Feishu Agent** 飞书应用的完整步骤，特别标注了**长连接（Long Connection）的严格配置顺序**与**文档/知识库授权差异**，避免常见踩坑。

---

## 1. 创建个人免费团队与企业自建应用

1. 访问 [飞书开放平台](https://open.feishu.cn/app) 并使用你的飞书账号登录。
   - 如果尚未有企业/组织，可在飞书客户端免费创建一个“个人测试团队”。
2. 点击 **创建企业自建应用**，填写应用名称（如 `Antigravity 助手`）、描述和图标。
3. 进入应用详情页 -> **凭证与基础信息**，复制：
   - **App ID** (`cli_...`)
   - **App Secret**
4. 在项目目录初始化配置并填入 `.env`：
   ```bash
   uv run feishu-agent init-config
   # 编辑 .env，填入 FEISHU_APP_ID 和 FEISHU_APP_SECRET
   ```
   > 长连接模式下 `FEISHU_ENCRYPT_KEY` 和 `FEISHU_VERIFICATION_TOKEN` 留空即可。

---

## 2. 启用机器人能力

1. 在应用左侧菜单进入 **应用能力 -> 添加应用能力**。
2. 添加 **机器人（Bot）** 能力。

---

## 3. 配置精确权限（Scopes）

在左侧菜单进入 **开发配置 -> 权限管理**，开通以下**应用身份权限（Tenant）**：

| 分类 | 权限 Scope | 用途 |
| --- | --- | --- |
| 消息发送 | `im:message:send_as_bot` | 机器人发送/更新文本和互动卡片消息 |
| 单聊消息 | `im:message.p2p_msg:readonly` | 接收用户私聊发送给机器人的消息 |
| 群聊 @消息 | `im:message.group_at_msg:readonly` | 接收群聊中 @机器人的消息 |
| 消息资源 | `im:resource` | 下载用户发来的图片和文件附件 |
| 云文档读写 | `docx:document` | 向飞书新版云文档写入、替换或删除内容块 |
| 云文档只读 | `docx:document:readonly` | 读取文档正文、元数据、大纲和块结构 |
| 云盘媒体 | `drive:drive` | 上传本地图片到文档图片块 |
| 知识库 | `wiki:wiki` | 将 `/wiki/<node_token>` 知识库链接解析为底层 `docx` 文档 ID |

> 提示：如果不需要群聊，可以不开启 `im:message.group_at_msg:readonly` 并在 `config.yaml` 中设置 `feishu.allow_group_at: false`。

---

## 4. 配置可用范围并发布首个版本

1. 左侧菜单进入 **版本管理与发布** -> **创建版本**。
2. 填写版本号（如 `0.0.1`）与更新说明。
3. **可用范围**：选择仅你自己（个人自建团队自动审批生效）。
4. 点击 **确认发布**。

---

## 5. 配置长连接（严格按照顺序！）

> **关键坑点**：飞书开放平台要求**本地长连接客户端先连上服务器**，后台才允许点击“保存”启用「使用长连接接收事件 / 回调」。如果还没启动本地程序就在网页点保存，会报错“未建立长连接”。

请严格按以下顺序操作：

### Step 5.1 先在本地启动握手模式

```bash
uv run feishu-agent handshake
```

等待终端出现 WebSocket 连接成功日志，**保持该终端不要关闭**。

### Step 5.2 在飞书后台保存长连接并订阅事件与回调

1. 回到飞书开放平台 -> 左侧菜单 **事件与回调**。
2. 在 **事件配置** 标签页：
   - 订阅方式选择 **「使用长连接接收事件」** -> 点击 **保存**。
   - 点击 **添加事件**，勾选并添加：
     - `im.message.receive_v1`（接收消息 v2.0）
3. 切换到 **回调配置** 标签页：
   - 订阅方式选择 **「使用长连接接收回调」** -> 点击 **保存**。
   - 点击 **添加回调**，勾选并添加：
     - `card.action.trigger`（卡片回传交互，用于高风险文档修改的“确认执行 / 取消修改”按钮）
4. 完成后回到 **版本管理与发布**，**再创建一个新版本（如 `0.0.2`）并发布**，确保事件和回调配置正式生效！
5. 回到终端按 `Ctrl+C` 退出 `handshake` 模式。

---

## 6. 授权应用访问云文档与知识库

开通 `docx:document` / `wiki:wiki` 仅代表应用**具备调用 API 的资格**，你仍需把机器人应用添加到具体文档或知识库的协作者中：

### 情况 A：普通云文档（`/docx/<document_id>`）

1. 在飞书打开目标云文档。
2. 点击右上角 **「...」（更多）** -> **「添加文档应用」**。
3. 搜索你创建的应用名称（如 `Antigravity 助手`），授予 **可编辑** 权限（如果只读可给可阅读权限）。

### 情况 B：知识库文档（`/wiki/<node_token>`）

1. 进入目标知识库 -> 左上角/右上角 **知识库设置** -> **成员设置**。
2. 点击 **添加成员**，搜索并添加你的应用为 **可编辑** 成员（或管理员）。
3. 授权后，知识库下的 `docx` 子文档都可以直接通过 `/wiki/<node_token>` 链接读写。

---

## 7. 首次运行与获取你的 `open_id`

`config.yaml` 默认 `feishu.allowed_open_ids: []`（默认拒绝所有未知用户），这是故意设计的安全护栏：

1. 注册本地 MCP 服务并执行环境自检：
   ```bash
   uv run feishu-agent install-mcp
   uv run feishu-agent doctor --check-network
   ```
2. 启动主服务：
   ```bash
   uv run feishu-agent run
   ```
3. 在飞书客户端找到你的机器人，给它私聊发一句 `你好`。
4. 机器人会礼貌提示未授权，同时终端日志会打印一行 `WARNING`：
   ```text
   Unauthorized sender blocked: open_id=ou_xxxxxxxxxxxxxxxxxxxx chat_id=oc_...
   ```
5. 复制该 `ou_...`，填入 `config.yaml`：
   ```yaml
   feishu:
     allowed_open_ids:
       - "ou_xxxxxxxxxxxxxxxxxxxx"
   ```
6. 重启 `feishu-agent run`，发送 `/help` 和 `/status` 验证即可！

---

## 8. 常见问题排查

| 现象 / 错误码 | 原因 | 解决方法 |
| --- | --- | --- |
| 保存「使用长连接」提示未检测到在线客户端 | 本地尚未建立长连接 | 先运行 `uv run feishu-agent handshake`，待连上后再点保存 |
| 发消息机器人无任何反应 | 新增事件/权限后未重新发布应用版本 | 到「版本管理与发布」创建新版本并发布 |
| `1770032` / `No permission` 访问文档失败 | 未把应用添加到该云文档或知识库成员 | 按第 6 节将应用添加到文档应用或知识库成员 |
| Wiki 节点报错不支持非 docx 类型 | 粘贴的是多维表格（bitable）/ 电子表格（sheet）节点 | 本项目仅操作新版文档（`docx`）类型节点 |
| 点击审批卡片按钮提示超时或无响应 | 未订阅 `card.action.trigger` 回调，或网络延迟超过 3s | 检查回调配置并发布新版本；也可直接发 `/confirm <审批编号>` 文本兜底 |
| `230099` 卡片发送失败 | 卡片 JSON Schema 校验失败或单卡超长 | 检查日志中的 `log_id`，确认未修改卡片 Schema 2.0 结构 |
| 群聊里 @机器人没反应 | 缺少 `im:message.group_at_msg:readonly` 权限或 `allow_group_at: false` | 开通权限、发布版本，并检查 `config.yaml` 中的 `allow_group_at` 和 `allowed_chat_ids` |
