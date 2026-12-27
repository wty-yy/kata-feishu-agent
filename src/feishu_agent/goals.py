"""Duration parser, directive parser, and prompt helpers for persistent `/goal` supervision."""

from __future__ import annotations

import re
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta

from feishu_agent.models import GoalTask

DEFAULT_GOAL_INTERVAL_SECONDS = 900  # 15 minutes
MIN_GOAL_INTERVAL_SECONDS = 60  # 1 minute
MAX_GOAL_INTERVAL_SECONDS = 14_400  # 4 hours
MAX_ALARM_DELAY_SECONDS = 30 * 86_400  # 30 days
MAX_CONSECUTIVE_GOAL_FAILURES = 5

_DURATION_TOKEN_RE = re.compile(
    r"^(?P<num>\d+(?:\.\d+)?)\s*(?P<unit>s|sec|secs|second|seconds|秒|m|min|mins|minute|minutes|分|分钟|h|hr|hrs|hour|hours|小时|时|d|day|days|天)$",
    re.IGNORECASE,
)
_HHMM_RE = re.compile(r"^(?P<h>\d{1,2}):(?P<m>\d{2})(?::(?P<s>\d{2}))?$")
_GOAL_COMPLETE_RE = re.compile(r"<!--\s*GOAL_COMPLETE\s*-->", re.IGNORECASE)
_GOAL_BLOCKED_RE = re.compile(
    r"<!--\s*GOAL_BLOCKED(?:\s*:\s*(?P<reason>.*?))?\s*-->",
    re.IGNORECASE | re.DOTALL,
)
_GOAL_NEXT_RE = re.compile(
    r"<!--\s*GOAL_NEXT\s*:\s*(?P<dur>[^>\n]+?)\s*-->",
    re.IGNORECASE,
)
_GOAL_MODEL_RE = re.compile(
    r"<!--\s*GOAL_MODEL\s*:\s*(?P<model>[^>\n]+?)\s*-->",
    re.IGNORECASE,
)

_GOAL_MODEL_CLEAR_TOKENS: frozenset[str] = frozenset(
    {"default", "none", "clear", "reset", "session", "auto"}
)
_GOAL_MODEL_ALIASES: dict[str, str] = {
    "he": "gemini-helium-xhigh",
    "helium": "gemini-helium-xhigh",
    "he-xhigh": "gemini-helium-xhigh",
    "helium-xhigh": "gemini-helium-xhigh",
    "gemini-helium-xhigh": "gemini-helium-xhigh",
    "he-high": "gemini-helium-high",
    "helium-high": "gemini-helium-high",
    "he-medium": "gemini-helium-medium",
    "helium-medium": "gemini-helium-medium",
    "he-low": "gemini-helium-low",
    "helium-low": "gemini-helium-low",
    "neon": "gemini-4-neon-xhigh",
    "neon-xhigh": "gemini-4-neon-xhigh",
    "gemini-4-neon-xhigh": "gemini-4-neon-xhigh",
    "neon-high": "gemini-4-neon-high",
    "gemini-4-neon-high": "gemini-4-neon-high",
}


def resolve_goal_model_alias(raw: str | None) -> str | None:
    """Normalize a Goal/Alarm model selector (`he`, `helium`, `neon`, `default`, or canonical model ID).

    Returns `None` when empty or explicitly requesting reset to the session default.
    """
    cleaned = (raw or "").strip()
    if not cleaned:
        return None
    low = cleaned.lower()
    if low in _GOAL_MODEL_CLEAR_TOKENS:
        return None
    return _GOAL_MODEL_ALIASES.get(low, cleaned)


@dataclass(slots=True)
class GoalDirectiveResult:
    """Parsed control directives extracted from an agent's goal check-in reply."""

    cleaned_response: str
    outcome: str  # "continue" | "complete" | "blocked"
    blocked_reason: str = ""
    next_interval_seconds: int | None = None
    has_model_directive: bool = False
    next_model_override: str | None = None


def parse_duration_seconds(
    raw: str,
    *,
    min_seconds: int = MIN_GOAL_INTERVAL_SECONDS,
    max_seconds: int = MAX_GOAL_INTERVAL_SECONDS,
) -> int | None:
    """Parse human-friendly duration tokens like `5m`, `30分钟`, `1.5h`, `90s` into clamped seconds."""
    cleaned = (raw or "").strip()
    if not cleaned:
        return None
    m = _DURATION_TOKEN_RE.match(cleaned)
    if not m:
        return None
    value = float(m.group("num"))
    unit = m.group("unit").lower()
    if unit in ("s", "sec", "secs", "second", "seconds", "秒"):
        total = int(round(value))
    elif unit in ("m", "min", "mins", "minute", "minutes", "分", "分钟"):
        total = int(round(value * 60))
    elif unit in ("d", "day", "days", "天"):
        total = int(round(value * 86_400))
    else:
        total = int(round(value * 3600))
    return max(min_seconds, min(max_seconds, total))


def parse_schedule_run_at(
    *,
    delay: str = "",
    run_at: str = "",
    now: datetime | None = None,
) -> datetime | None:
    """Resolve either a relative `delay` (e.g. `30m`, `2h`) or absolute `run_at` (`08:30`, `2026-12-18 08:30`, ISO) into UTC datetime."""
    ref_utc = (now or datetime.now(UTC)).astimezone(UTC)
    clean_delay = (delay or "").strip()
    clean_at = (run_at or "").strip()

    if clean_delay:
        sec = parse_duration_seconds(
            clean_delay,
            min_seconds=10,
            max_seconds=MAX_ALARM_DELAY_SECONDS,
        )
        if sec is None:
            return None
        return ref_utc + timedelta(seconds=sec)

    if not clean_at:
        return None

    local_now = ref_utc.astimezone()
    m_hm = _HHMM_RE.match(clean_at)
    if m_hm:
        hh, mm, ss = int(m_hm.group("h")), int(m_hm.group("m")), int(m_hm.group("s") or 0)
        if not (0 <= hh <= 23 and 0 <= mm <= 59 and 0 <= ss <= 59):
            return None
        candidate = local_now.replace(hour=hh, minute=mm, second=ss, microsecond=0)
        if candidate <= local_now:
            candidate = candidate + timedelta(days=1)
        return candidate.astimezone(UTC)

    # ISO-8601 or `YYYY-MM-DD HH:MM[:SS]`
    normalized = clean_at.replace("/", "-").replace(" ", "T")
    try:
        dt = datetime.fromisoformat(normalized.replace("Z", "+00:00"))
    except ValueError:
        return None
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=local_now.tzinfo)
    return dt.astimezone(UTC)


def compute_anchored_next_run_at(
    prev_scheduled_iso: str,
    interval_seconds: int,
    *,
    now: datetime | None = None,
) -> datetime:
    """Advance a recurring alarm by whole multiples of `interval_seconds` from its previous
    scheduled slot so wall-clock schedules (e.g. daily 23:00) never drift by execution time.
    """
    ref_utc = (now or datetime.now(UTC)).astimezone(UTC)
    step = max(60, int(interval_seconds))
    try:
        prev_dt = datetime.fromisoformat(
            (prev_scheduled_iso or "").strip().replace("Z", "+00:00")
        )
        prev_dt = (
            prev_dt.replace(tzinfo=UTC)
            if prev_dt.tzinfo is None
            else prev_dt.astimezone(UTC)
        )
    except ValueError:
        return ref_utc + timedelta(seconds=step)

    if prev_dt > ref_utc:
        return prev_dt

    elapsed_seconds = (ref_utc - prev_dt).total_seconds()
    steps_ahead = int(elapsed_seconds // step) + 1
    return prev_dt + timedelta(seconds=steps_ahead * step)


def format_duration_cn(seconds: int) -> str:
    """Format an interval in seconds into concise Chinese text (e.g. `15 分钟`, `1 小时 30 分钟`)."""
    sec = max(0, int(seconds))
    if sec < 60:
        return f"{sec} 秒"
    mins, rem_s = divmod(sec, 60)
    hours, rem_m = divmod(mins, 60)
    days, rem_h = divmod(hours, 24)
    if days > 0 and rem_h > 0:
        return f"{days} 天 {rem_h} 小时"
    if days > 0:
        return f"{days} 天"
    if hours > 0 and rem_m > 0:
        return f"{hours} 小时 {rem_m} 分钟"
    if hours > 0:
        return f"{hours} 小时"
    if rem_s > 0:
        return f"{mins} 分 {rem_s} 秒"
    return f"{mins} 分钟"


def parse_goal_directives(response_text: str) -> GoalDirectiveResult:
    """Extract `<!-- GOAL_* -->` control directives and strip them from user-visible Markdown."""
    raw = response_text or ""
    outcome = "continue"
    blocked_reason = ""
    next_interval: int | None = None
    has_model_directive = False
    next_model_override: str | None = None

    m_next = _GOAL_NEXT_RE.search(raw)
    if m_next:
        next_interval = parse_duration_seconds(m_next.group("dur"))

    m_model = _GOAL_MODEL_RE.search(raw)
    if m_model:
        has_model_directive = True
        next_model_override = resolve_goal_model_alias(m_model.group("model"))

    m_blocked = _GOAL_BLOCKED_RE.search(raw)
    if m_blocked:
        outcome = "blocked"
        blocked_reason = (m_blocked.group("reason") or "").strip()

    if _GOAL_COMPLETE_RE.search(raw):
        outcome = "complete"
        blocked_reason = ""

    cleaned = _GOAL_COMPLETE_RE.sub("", raw)
    cleaned = _GOAL_BLOCKED_RE.sub("", cleaned)
    cleaned = _GOAL_NEXT_RE.sub("", cleaned)
    cleaned = _GOAL_MODEL_RE.sub("", cleaned)
    cleaned = re.sub(r"\n{3,}", "\n\n", cleaned).strip()

    return GoalDirectiveResult(
        cleaned_response=cleaned,
        outcome=outcome,
        blocked_reason=blocked_reason,
        next_interval_seconds=next_interval,
        has_model_directive=has_model_directive,
        next_model_override=next_model_override,
    )


def build_alarm_turn_user_text(goal: GoalTask, *, iteration_num: int) -> str:
    """Build the user-request body when an agent-scheduled alarm (`task_kind='agent_alarm'`) fires."""
    recurring = goal.max_iterations == 0 and goal.interval_seconds > 0
    recur_note = (
        f"这是一个周期性定时任务（第 {iteration_num} 次触发，每 {format_duration_cn(goal.interval_seconds)} 重复；如需提前结束可附 `<!-- GOAL_COMPLETE -->`）。"
        if recurring
        else "这是一个已到点的单次定时任务（本次执行完毕后将自动结束；如需再次定时可调用 `schedule_feishu_alarm`）。"
    )
    return (
        f"[FEISHU SCHEDULED ALARM · {goal.goal_id} · Run #{iteration_num}]\n"
        f"你之前设定的定时任务已到点唤醒。{recur_note}\n\n"
        f"## 定时任务内容\n"
        f"{goal.goal_prompt}\n\n"
        "请立即执行上述任务并将结果简洁清晰地回复给用户（如需附图表可调用 `send_image_to_chat`）。"
    )


def build_goal_turn_user_text(
    goal: GoalTask,
    *,
    iteration_num: int,
    is_first: bool,
) -> str:
    """Build the user-request body fed into `PromptBuilder` for a scheduled `/goal` check-in."""
    default_interval_str = format_duration_cn(goal.interval_seconds)
    phase_line = (
        "这是本目标的【首次启动与检查（第 1 轮）】，请立即开始执行/检查当前状态。"
        if is_first
        else f"这是本目标的【定时巡检（第 {iteration_num} 轮）】，请检查最新进展并在必要时采取下一步行动。"
    )
    return (
        f"[FEISHU GOAL SUPERVISOR · {goal.goal_id} · Check #{iteration_num}]\n"
        f"{phase_line}\n\n"
        f"## 长期目标（Goal）\n"
        f"{goal.goal_prompt}\n\n"
        "## 目标监督执行规范（严格遵守）\n"
        "1. **不要**调用 `schedule` 工具或运行长时间 `sleep` 阻塞当前回合 —— `feishu-agent` 后台持久化调度器会自动在下一周期唤醒你继续监督（且支持跨服务重启）。\n"
        "2. 在本回合内立即检查最新状态 / 推进可执行步骤，并用简洁清晰的 Markdown 汇报当前进展、关键指标或发现的问题。\n"
        "3. 如果有生成图表或关键截图，可调用 `send_image_to_chat` 直接发图给用户。\n"
        "4. **复杂异常自动升档规则**：若本轮运行在轻量巡检模型（如 `Helium`）上，且排查发现真实代码报错、指标异常或需要深度算法/架构决策，请**当场调用 `invoke_subagent(..., Model='Gemini Neon (XHigh)')`** 做深度分析后再向用户汇报。\n"
        "5. **必须在回复末尾附加以下控制标记之一**（系统会自动解析并隐藏，不会暴露给用户）：\n"
        "   - 若目标已 **100% 完成并验证通过**：输出 `<!-- GOAL_COMPLETE -->`\n"
        "   - 若遇到必须人工决策/授权/报错阻塞而无法自行继续：输出 `<!-- GOAL_BLOCKED: 简明原因 -->`\n"
        f"   - 若目标仍在进行中需要继续监督：可输出 `<!-- GOAL_NEXT: 15m -->` 动态指定下次巡检间隔"
        f"（如 `2m`、`5m`、`15m`、`30m`、`1h`，不输出则按默认间隔 {default_interval_str} 唤醒）。\n"
        "   - 可选：若下轮巡检进入里程碑/深度验收节点，可附加 `<!-- GOAL_MODEL: neon -->`（下轮自动升为 Neon XHigh）；"
        "切回常规盯盘时附加 `<!-- GOAL_MODEL: he -->` 或 `<!-- GOAL_MODEL: default -->`。"
    )
