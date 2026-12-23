"""High-DPI Pillow renderer for distributed Antigravity `/swarm` collaboration graphs."""

from __future__ import annotations

import io
import math
import re
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

from feishu_agent.agy.swarm import SwarmEdge, SwarmMember, SwarmSnapshot

# Color palette (modern dark-slate command center; readable in both Feishu light & dark themes)
_BG = (15, 23, 42)
_PANEL_BG = (24, 34, 54)
_PANEL_BORDER = (51, 65, 85)
_NODE_BG = (30, 41, 59)
_NODE_COORD_BG = (39, 44, 82)
_TEXT_PRIMARY = (241, 245, 249)
_TEXT_SECONDARY = (148, 163, 184)
_TEXT_MUTED = (100, 116, 139)
_BADGE_BG = (15, 23, 42)

_STATE_COLORS: dict[str, tuple[int, int, int]] = {
    "working": (34, 197, 94),   # green-500
    "waiting": (56, 189, 248),  # sky-400
    "stopped": (250, 204, 21),  # yellow-400
    "killed": (148, 163, 184),  # slate-400
}
_COORD_ACCENT = (129, 140, 248)  # indigo-400

_EDGE_COLORS: dict[str, tuple[int, int, int]] = {
    "dispatch": (56, 189, 248),  # coordinator -> worker (sky)
    "report": (52, 211, 153),    # worker -> coordinator (emerald)
    "peer": (251, 191, 36),      # worker <-> worker (amber)
}

_STATE_LABELS_CN: dict[str, str] = {
    "working": "运行中",
    "waiting": "待命中",
    "stopped": "已暂停",
    "killed": "已结束",
}

_STATUS_PILL: dict[str, tuple[str, tuple[int, int, int], tuple[int, int, int]]] = {
    "active": ("运行中", (20, 83, 45), (134, 239, 172)),
    "waiting": ("待命中", (12, 74, 110), (125, 211, 252)),
    "completed": ("已完成", (22, 101, 52), (187, 247, 208)),
}

_BOLD_FONT_CANDIDATES: tuple[tuple[str, int], ...] = (
    ("/usr/share/fonts/opentype/noto/NotoSansCJK-Bold.ttc", 2),
    ("/usr/share/fonts/opentype/noto/NotoSansCJK-Bold.ttc", 0),
    ("/usr/share/fonts/opentype/noto/NotoSansCJK-Medium.ttc", 2),
    ("/usr/share/fonts/truetype/noto/NotoSansCJK-Bold.ttc", 2),
    ("/usr/share/fonts/truetype/droid/DroidSansFallbackFull.ttf", 0),
    ("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", 0),
)

_REGULAR_FONT_CANDIDATES: tuple[tuple[str, int], ...] = (
    ("/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc", 2),
    ("/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc", 0),
    ("/usr/share/fonts/opentype/noto/NotoSansCJK-Medium.ttc", 2),
    ("/usr/share/fonts/truetype/noto/NotoSansCJK-Regular.ttc", 2),
    ("/usr/share/fonts/truetype/droid/DroidSansFallbackFull.ttf", 0),
    ("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", 0),
)

_MAX_GRAPH_NODES = 12


def _load_font(size: int, *, bold: bool = False) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    candidates = _BOLD_FONT_CANDIDATES if bold else _REGULAR_FONT_CANDIDATES
    for font_path, idx in candidates:
        if not Path(font_path).is_file():
            continue
        try:
            return ImageFont.truetype(font_path, size=size, index=idx)
        except OSError:
            continue
    return ImageFont.load_default()


def _text_width(
    draw: ImageDraw.ImageDraw,
    text: str,
    font: ImageFont.FreeTypeFont | ImageFont.ImageFont,
) -> float:
    if not text:
        return 0.0
    bbox = draw.textbbox((0, 0), text, font=font)
    return float(bbox[2] - bbox[0])


def _fit_text(
    draw: ImageDraw.ImageDraw,
    text: str,
    font: ImageFont.FreeTypeFont | ImageFont.ImageFont,
    max_width: float,
) -> str:
    clean = " ".join((text or "").split())
    if not clean or max_width <= 12:
        return ""
    if _text_width(draw, clean, font) <= max_width:
        return clean
    lo, hi = 1, len(clean)
    best = "…"
    while lo <= hi:
        mid = (lo + hi) // 2
        cand = clean[:mid].rstrip() + "…"
        if _text_width(draw, cand, font) <= max_width:
            best = cand
            lo = mid + 1
        else:
            hi = mid - 1
    return best


def _select_graph_members(snapshot: SwarmSnapshot) -> tuple[list[SwarmMember], int]:
    """Select up to `_MAX_GRAPH_NODES` most relevant members for clean non-overlapping graph layout."""
    if len(snapshot.members) <= _MAX_GRAPH_NODES:
        return list(snapshot.members), 0

    plan_members: set[str] = set()
    for t in snapshot.threads:
        plan_members.update(t.tasks)

    coord = [m for m in snapshot.members if m.role == "coordinator" or m.name == "coordinator"]
    others = [m for m in snapshot.members if m not in coord]

    def _priority(m: SwarmMember) -> tuple[int, int, int, int, str]:
        active_rank = 0 if m.state == "working" else (1 if m.state == "waiting" else 2)
        in_plan = 0 if m.name in plan_members else 1
        is_monitor = 1 if m.name.lower() == "monitor" else 0
        activity = -(m.post_count + m.mention_in_count + m.mention_out_count)
        return (is_monitor, active_rank, in_plan, activity, m.name)

    others.sort(key=_priority)
    selected = coord + others[: max(0, _MAX_GRAPH_NODES - len(coord))]
    omitted = max(0, len(snapshot.members) - len(selected))
    return selected, omitted


def _quad_bezier_points(
    p0: tuple[float, float],
    p1: tuple[float, float],
    p2: tuple[float, float],
    steps: int = 28,
) -> list[tuple[float, float]]:
    pts: list[tuple[float, float]] = []
    for i in range(steps + 1):
        t = i / steps
        inv = 1.0 - t
        x = inv * inv * p0[0] + 2.0 * inv * t * p1[0] + t * t * p2[0]
        y = inv * inv * p0[1] + 2.0 * inv * t * p1[1] + t * t * p2[1]
        pts.append((x, y))
    return pts


def _clip_to_rect(
    cx: float,
    cy: float,
    tx: float,
    ty: float,
    half_w: float,
    half_h: float,
    pad: float,
) -> tuple[float, float]:
    """Find intersection of ray `(cx, cy) -> (tx, ty)` with padded node rectangle boundary."""
    dx = tx - cx
    dy = ty - cy
    if abs(dx) < 1e-6 and abs(dy) < 1e-6:
        return cx, cy
    hw = half_w + pad
    hh = half_h + pad
    scale_x = hw / abs(dx) if abs(dx) > 1e-6 else float("inf")
    scale_y = hh / abs(dy) if abs(dy) > 1e-6 else float("inf")
    scale = min(scale_x, scale_y)
    return cx + dx * scale, cy + dy * scale


def _draw_arrow_edge(
    draw: ImageDraw.ImageDraw,
    src_pos: tuple[float, float],
    dst_pos: tuple[float, float],
    src_box: tuple[float, float],
    dst_box: tuple[float, float],
    *,
    edge: SwarmEdge,
    max_count: int,
    has_reverse: bool,
    scale: int,
    badge_font: ImageFont.FreeTypeFont | ImageFont.ImageFont,
) -> None:
    sx, sy = src_pos
    dx, dy = dst_pos
    vx, vy = dx - sx, dy - sy
    dist = math.hypot(vx, vy)
    if dist < 1e-3:
        return

    # Perpendicular unit vector (always curve to right-hand side so A->B and B->A separate cleanly)
    nx, ny = -vy / dist, vx / dist
    curve_offset = (dist * 0.16 if has_reverse else dist * 0.08)
    ctrl_x = (sx + dx) * 0.5 + nx * curve_offset
    ctrl_y = (sy + dy) * 0.5 + ny * curve_offset

    start_pt = _clip_to_rect(sx, sy, ctrl_x, ctrl_y, src_box[0], src_box[1], pad=4 * scale)
    end_pt = _clip_to_rect(dx, dy, ctrl_x, ctrl_y, dst_box[0], dst_box[1], pad=7 * scale)

    # Pull end point slightly back so arrowhead tip touches the padded border cleanly
    pts = _quad_bezier_points(start_pt, (ctrl_x, ctrl_y), end_pt, steps=28)
    color = _EDGE_COLORS.get(edge.kind, _EDGE_COLORS["peer"])
    norm = (edge.count / max(1, max_count)) if max_count > 1 else 0.5
    width = int(round((1.8 + 3.2 * norm) * scale))

    draw.line(pts, fill=color, width=width, joint="curve")

    # Arrowhead aligned with final Bezier tangent
    tip_x, tip_y = pts[-1]
    prev_x, prev_y = pts[-3]
    ang = math.atan2(tip_y - prev_y, tip_x - prev_x)
    head_len = (10 + 3 * norm) * scale
    head_spread = math.radians(25)
    left_pt = (
        tip_x - head_len * math.cos(ang - head_spread),
        tip_y - head_len * math.sin(ang - head_spread),
    )
    right_pt = (
        tip_x - head_len * math.cos(ang + head_spread),
        tip_y - head_len * math.sin(ang + head_spread),
    )
    draw.polygon([(tip_x, tip_y), left_pt, right_pt], fill=color)

    # Midpoint mention-count pill
    mid_idx = len(pts) // 2
    mx, my = pts[mid_idx]
    label = str(edge.count)
    tw = _text_width(draw, label, badge_font)
    r_x = max(9 * scale, tw * 0.5 + 5 * scale)
    r_y = 9 * scale
    draw.rounded_rectangle(
        [mx - r_x, my - r_y, mx + r_x, my + r_y],
        radius=9 * scale,
        fill=_BADGE_BG,
        outline=color,
        width=max(1, int(1.2 * scale)),
    )
    draw.text((mx, my), label, fill=color, font=badge_font, anchor="mm")


def render_swarm_graph_png(snapshot: SwarmSnapshot) -> bytes:
    """Render a crisp 2x-supersampled PNG visualizing a Swarm's distributed graph & roster."""
    S = 2  # 2x supersampling for smooth anti-aliased lines, circles, and text
    W = 1280 * S
    PAD = 28 * S
    GAP = 20 * S
    HEADER_H = 112 * S
    FOOTER_H = 122 * S

    selected_members, omitted_graph = _select_graph_members(snapshot)
    selected_names = {m.name for m in selected_members}

    # Dynamic body height sized to fit threads + roster comfortably
    shown_threads = snapshot.threads[:4]
    shown_roster = snapshot.members[:10]
    right_needed = (
        (46 + len(shown_threads) * 56 + 18 if shown_threads else 0)
        + 46
        + max(3, len(shown_roster)) * 42
        + 26
    ) * S
    BODY_H = max(560 * S, right_needed)
    H = PAD + HEADER_H + GAP + BODY_H + GAP + FOOTER_H + PAD

    img = Image.new("RGB", (W, H), _BG)
    draw = ImageDraw.Draw(img)

    f_badge = _load_font(12 * S, bold=True)
    f_title = _load_font(23 * S, bold=True)
    f_sub = _load_font(13 * S, bold=False)
    f_sec = _load_font(15 * S, bold=True)
    f_node = _load_font(13 * S, bold=True)
    f_node_sub = _load_font(10 * S, bold=False)
    f_small = _load_font(12 * S, bold=False)
    f_small_b = _load_font(12 * S, bold=True)
    f_tiny = _load_font(11 * S, bold=False)
    f_edge_num = _load_font(10 * S, bold=True)

    # ------------------------------------------------------------------
    # 1. Header Panel
    # ------------------------------------------------------------------
    hx0, hy0, hx1, hy1 = PAD, PAD, W - PAD, PAD + HEADER_H
    draw.rounded_rectangle(
        [hx0, hy0, hx1, hy1],
        radius=16 * S,
        fill=_PANEL_BG,
        outline=_PANEL_BORDER,
        width=S,
    )

    # Top-left SWARM ID badge
    tag_text = f"SWARM · {snapshot.short_id}"
    tag_w = _text_width(draw, tag_text, f_badge) + 20 * S
    draw.rounded_rectangle(
        [hx0 + 20 * S, hy0 + 16 * S, hx0 + 20 * S + tag_w, hy0 + 40 * S],
        radius=12 * S,
        fill=(49, 46, 129),
        outline=_COORD_ACCENT,
        width=S,
    )
    draw.text(
        (hx0 + 20 * S + tag_w * 0.5, hy0 + 28 * S),
        tag_text,
        fill=(224, 231, 255),
        font=f_badge,
        anchor="mm",
    )

    # Status pill right next to swarm tag
    st_label, st_bg, st_fg = _STATUS_PILL.get(
        snapshot.status, ("待命中", (30, 41, 59), _TEXT_PRIMARY)
    )
    st_x0 = hx0 + 20 * S + tag_w + 10 * S
    st_w = _text_width(draw, st_label, f_badge) + 22 * S
    draw.rounded_rectangle(
        [st_x0, hy0 + 16 * S, st_x0 + st_w, hy0 + 40 * S],
        radius=12 * S,
        fill=st_bg,
    )
    draw.text(
        (st_x0 + st_w * 0.5, hy0 + 28 * S),
        st_label,
        fill=st_fg,
        font=f_badge,
        anchor="mm",
    )

    # KPI pills on header right
    kpi_specs = [
        (f"{len(snapshot.members)} 成员", _TEXT_PRIMARY),
        (f"{snapshot.working_count} 运行中", _STATE_COLORS["working"]),
        (f"{snapshot.total_posts} 留言", (125, 211, 252)),
    ]
    kpi_right = hx1 - 20 * S
    for k_text, k_color in reversed(kpi_specs):
        kw = _text_width(draw, k_text, f_small_b) + 24 * S
        kx0 = kpi_right - kw
        draw.rounded_rectangle(
            [kx0, hy0 + 18 * S, kpi_right, hy0 + 46 * S],
            radius=12 * S,
            fill=_NODE_BG,
            outline=_PANEL_BORDER,
            width=S,
        )
        draw.text(
            (kx0 + kw * 0.5, hy0 + 32 * S),
            k_text,
            fill=k_color,
            font=f_small_b,
            anchor="mm",
        )
        kpi_right = kx0 - 10 * S

    # Title & Goal line
    title_max_w = max(300 * S, (kpi_right - hx0 - 30 * S))
    title_fit = _fit_text(draw, snapshot.title, f_title, title_max_w)
    draw.text((hx0 + 20 * S, hy0 + 50 * S), title_fit, fill=_TEXT_PRIMARY, font=f_title)

    goal_sub = snapshot.goal_line or snapshot.goal_title
    if snapshot.updated_at:
        meta_tail = f"更新：{snapshot.updated_at}"
        sub_text = f"{goal_sub}  ·  {meta_tail}" if goal_sub else meta_tail
    else:
        sub_text = goal_sub
    if sub_text:
        sub_fit = _fit_text(draw, sub_text, f_sub, (hx1 - hx0) - 40 * S)
        draw.text((hx0 + 20 * S, hy0 + 82 * S), sub_fit, fill=_TEXT_SECONDARY, font=f_sub)

    # ------------------------------------------------------------------
    # 2. Body Panels (Left: Collaboration Graph, Right: Threads & Roster)
    # ------------------------------------------------------------------
    by0 = hy1 + GAP
    by1 = by0 + BODY_H
    LEFT_W = 710 * S
    lx0, lx1 = PAD, PAD + LEFT_W
    rx0, rx1 = lx1 + GAP, W - PAD

    # Left panel container
    draw.rounded_rectangle(
        [lx0, by0, lx1, by1],
        radius=16 * S,
        fill=_PANEL_BG,
        outline=_PANEL_BORDER,
        width=S,
    )
    graph_title = "分布式协作关系图（@mention 交互权重）"
    draw.text((lx0 + 20 * S, by0 + 16 * S), graph_title, fill=_TEXT_PRIMARY, font=f_sec)
    if omitted_graph > 0:
        omit_txt = f"展示核心 {len(selected_members)} 名（其余 {omitted_graph} 名已归档）"
        draw.text((lx1 - 20 * S, by0 + 19 * S), omit_txt, fill=_TEXT_MUTED, font=f_tiny, anchor="ra")

    # Compute node positions inside left panel
    gx0, gy0 = lx0 + 24 * S, by0 + 54 * S
    gx1, gy1 = lx1 - 24 * S, by1 - 24 * S
    gcx = (gx0 + gx1) * 0.5
    gcy = (gy0 + gy1) * 0.5

    coord_member = next(
        (m for m in selected_members if m.role == "coordinator" or m.name == "coordinator"),
        selected_members[0] if selected_members else None,
    )
    outer_members = [m for m in selected_members if m is not coord_member]

    # Size nodes dynamically so dense rings never overlap
    n_outer = len(outer_members)
    if n_outer <= 5:
        node_hw, node_hh = 80 * S, 27 * S
    elif n_outer <= 8:
        node_hw, node_hh = 72 * S, 25 * S
    else:
        node_hw, node_hh = 66 * S, 23 * S
    coord_hw, coord_hh = 86 * S, 30 * S

    node_positions: dict[str, tuple[float, float]] = {}
    node_boxes: dict[str, tuple[float, float]] = {}

    if coord_member is not None:
        node_positions[coord_member.name] = (gcx, gcy)
        node_boxes[coord_member.name] = (coord_hw, coord_hh)

    if n_outer > 0:
        rad_x = max(120 * S, (gx1 - gx0) * 0.5 - node_hw - 10 * S)
        rad_y = max(110 * S, (gy1 - gy0) * 0.5 - node_hh - 10 * S)
        # Put monitor at bottom-right if present; sort remaining workers by thread grouping
        thread_rank: dict[str, int] = {}
        for tidx, thread in enumerate(snapshot.threads):
            for tname in thread.tasks:
                thread_rank.setdefault(tname, tidx)
        ordered_outer = sorted(
            outer_members,
            key=lambda m: (1 if m.name.lower() == "monitor" else 0, thread_rank.get(m.name, 99), m.name),
        )
        start_angle = -math.pi * 0.5
        for idx, m in enumerate(ordered_outer):
            angle = start_angle + (2.0 * math.pi * idx) / n_outer
            nx = gcx + rad_x * math.cos(angle)
            ny = gcy + rad_y * math.sin(angle)
            node_positions[m.name] = (nx, ny)
            node_boxes[m.name] = (node_hw, node_hh)

    # Subtle orbital guide ring
    if n_outer >= 2:
        rad_x = max(120 * S, (gx1 - gx0) * 0.5 - node_hw - 10 * S)
        rad_y = max(110 * S, (gy1 - gy0) * 0.5 - node_hh - 10 * S)
        draw.ellipse(
            [gcx - rad_x, gcy - rad_y, gcx + rad_x, gcy + rad_y],
            outline=(36, 49, 74),
            width=S,
        )

    # Draw directed edges first (underneath nodes)
    visible_edges = [
        e for e in snapshot.edges if e.source in selected_names and e.target in selected_names
    ]
    edge_pairs = {(e.source, e.target) for e in visible_edges}
    max_edge_count = max((e.count for e in visible_edges), default=1)
    for edge in visible_edges:
        _draw_arrow_edge(
            draw,
            node_positions[edge.source],
            node_positions[edge.target],
            node_boxes[edge.source],
            node_boxes[edge.target],
            edge=edge,
            max_count=max_edge_count,
            has_reverse=((edge.target, edge.source) in edge_pairs),
            scale=S,
            badge_font=f_edge_num,
        )

    # Draw nodes on top of edges
    for m in selected_members:
        nx, ny = node_positions[m.name]
        hw, hh = node_boxes[m.name]
        is_coord = m is coord_member
        border_color = _COORD_ACCENT if is_coord else _STATE_COLORS.get(m.state, _PANEL_BORDER)
        fill_color = _NODE_COORD_BG if is_coord else _NODE_BG

        draw.rounded_rectangle(
            [nx - hw, ny - hh, nx + hw, ny + hh],
            radius=12 * S,
            fill=fill_color,
            outline=border_color,
            width=2 * S if (is_coord or m.state == "working") else int(1.5 * S),
        )

        # Status dot + @name on upper line
        dot_r = 4.5 * S
        dot_color = _STATE_COLORS.get(m.state, _TEXT_MUTED)
        dot_x = nx - hw + 13 * S
        dot_y = ny - 8 * S
        draw.ellipse(
            [dot_x - dot_r, dot_y - dot_r, dot_x + dot_r, dot_y + dot_r],
            fill=dot_color,
        )
        name_fit = _fit_text(draw, f"@{m.name}", f_node, (hw * 2) - 28 * S)
        draw.text((dot_x + 9 * S, dot_y), name_fit, fill=_TEXT_PRIMARY, font=f_node, anchor="lm")

        # Sub-line: state / post count / workspace badge
        sub_bits: list[str] = []
        if is_coord:
            sub_bits.append("协调者")
        else:
            sub_bits.append(_STATE_LABELS_CN.get(m.state, m.state))
        if m.post_count > 0:
            sub_bits.append(f"{m.post_count}帖")
        if m.workspace_mode and m.workspace_mode != "inherit":
            sub_bits.append(m.workspace_mode)
        sub_fit = _fit_text(draw, " · ".join(sub_bits), f_node_sub, (hw * 2) - 18 * S)
        draw.text((nx, ny + 11 * S), sub_fit, fill=_TEXT_SECONDARY, font=f_node_sub, anchor="mm")

    if not selected_members:
        draw.text(
            (gcx, gcy),
            "暂无成员数据",
            fill=_TEXT_MUTED,
            font=f_sec,
            anchor="mm",
        )

    # ------------------------------------------------------------------
    # 3. Right Panel: Parallel Threads + Member Roster
    # ------------------------------------------------------------------
    draw.rounded_rectangle(
        [rx0, by0, rx1, by1],
        radius=16 * S,
        fill=_PANEL_BG,
        outline=_PANEL_BORDER,
        width=S,
    )
    cursor_y = by0 + 16 * S
    inner_x0 = rx0 + 20 * S
    inner_x1 = rx1 - 20 * S
    inner_w = inner_x1 - inner_x0
    member_by_name = {m.name: m for m in snapshot.members}

    if shown_threads:
        draw.text((inner_x0, cursor_y), "并行任务线程（Threads）", fill=_TEXT_PRIMARY, font=f_sec)
        cursor_y += 30 * S
        for th in shown_threads:
            th_h = 48 * S
            draw.rounded_rectangle(
                [inner_x0, cursor_y, inner_x1, cursor_y + th_h],
                radius=10 * S,
                fill=_NODE_BG,
                outline=_PANEL_BORDER,
                width=S,
            )
            th_title = _fit_text(draw, th.title, f_small_b, inner_w - 20 * S)
            draw.text((inner_x0 + 10 * S, cursor_y + 7 * S), th_title, fill=_TEXT_PRIMARY, font=f_small_b)

            # Member chips on second line
            chip_x = inner_x0 + 10 * S
            chip_y = cursor_y + 27 * S
            for tname in th.tasks[:4]:
                mem = member_by_name.get(tname)
                m_color = _STATE_COLORS.get(mem.state if mem else "waiting", _TEXT_MUTED)
                chip_label = f"@{tname}"
                cw = _text_width(draw, chip_label, f_tiny) + 20 * S
                if chip_x + cw > inner_x1 - 8 * S:
                    break
                draw.rounded_rectangle(
                    [chip_x, chip_y, chip_x + cw, chip_y + 16 * S],
                    radius=8 * S,
                    fill=_BADGE_BG,
                    outline=m_color,
                    width=S,
                )
                draw.ellipse(
                    [chip_x + 5 * S, chip_y + 5 * S, chip_x + 11 * S, chip_y + 11 * S],
                    fill=m_color,
                )
                draw.text(
                    (chip_x + 14 * S, chip_y + 8 * S),
                    chip_label,
                    fill=_TEXT_PRIMARY,
                    font=f_tiny,
                    anchor="lm",
                )
                chip_x += cw + 6 * S
            cursor_y += th_h + 8 * S
        cursor_y += 10 * S

    # Roster section
    roster_hdr = f"成员分工与状态（共 {len(snapshot.members)} 名）"
    draw.text((inner_x0, cursor_y), roster_hdr, fill=_TEXT_PRIMARY, font=f_sec)
    cursor_y += 30 * S

    for m in shown_roster:
        if cursor_y + 38 * S > by1 - 12 * S:
            break
        row_h = 36 * S
        draw.rounded_rectangle(
            [inner_x0, cursor_y, inner_x1, cursor_y + row_h],
            radius=8 * S,
            fill=_NODE_BG,
        )
        m_color = _STATE_COLORS.get(m.state, _TEXT_MUTED)
        draw.ellipse(
            [inner_x0 + 10 * S, cursor_y + 13 * S, inner_x0 + 19 * S, cursor_y + 22 * S],
            fill=m_color,
        )
        name_txt = _fit_text(draw, f"@{m.name}", f_small_b, 140 * S)
        draw.text((inner_x0 + 26 * S, cursor_y + 18 * S), name_txt, fill=_TEXT_PRIMARY, font=f_small_b, anchor="lm")

        # Right-aligned stats (posts + compact model)
        stat_bits: list[str] = []
        if m.post_count > 0:
            stat_bits.append(f"{m.post_count}帖")
        if m.compact_model:
            stat_bits.append(m.compact_model)
        stat_str = " · ".join(stat_bits) or _STATE_LABELS_CN.get(m.state, m.state)
        stat_w = _text_width(draw, stat_str, f_tiny)
        draw.text(
            (inner_x1 - 10 * S, cursor_y + 18 * S),
            stat_str,
            fill=_TEXT_MUTED,
            font=f_tiny,
            anchor="rm",
        )

        # Middle task snippet
        task_x = inner_x0 + 168 * S
        task_max_w = (inner_x1 - 18 * S - stat_w) - task_x
        if task_max_w > 40 * S and m.task_summary:
            task_fit = _fit_text(draw, m.task_summary, f_tiny, task_max_w)
            draw.text((task_x, cursor_y + 18 * S), task_fit, fill=_TEXT_SECONDARY, font=f_tiny, anchor="lm")

        cursor_y += row_h + 6 * S

    if len(snapshot.members) > len(shown_roster):
        more_txt = f"… 以及其余 {len(snapshot.members) - len(shown_roster)} 名成员"
        draw.text((inner_x0 + 6 * S, min(by1 - 22 * S, cursor_y + 2 * S)), more_txt, fill=_TEXT_MUTED, font=f_tiny)

    # ------------------------------------------------------------------
    # 4. Footer Panel: Recent Board Timeline + Legend
    # ------------------------------------------------------------------
    fy0 = by1 + GAP
    fy1 = fy0 + FOOTER_H
    draw.rounded_rectangle(
        [PAD, fy0, W - PAD, fy1],
        radius=16 * S,
        fill=_PANEL_BG,
        outline=_PANEL_BORDER,
        width=S,
    )
    draw.text((PAD + 20 * S, fy0 + 12 * S), "最新留言板时间线", fill=_TEXT_PRIMARY, font=f_small_b)

    # Legend on footer top-right
    legend_items = [
        ("运行中", _STATE_COLORS["working"], True),
        ("待命中", _STATE_COLORS["waiting"], True),
        ("已结束", _STATE_COLORS["killed"], True),
        ("协调派发", _EDGE_COLORS["dispatch"], False),
        ("成员回报", _EDGE_COLORS["report"], False),
        ("成员互协", _EDGE_COLORS["peer"], False),
    ]
    leg_x = W - PAD - 20 * S
    leg_y = fy0 + 19 * S
    for label, col, is_dot in reversed(legend_items):
        lw = _text_width(draw, label, f_tiny)
        leg_x -= lw
        draw.text((leg_x, leg_y), label, fill=_TEXT_SECONDARY, font=f_tiny, anchor="lm")
        if is_dot:
            leg_x -= 12 * S
            draw.ellipse([leg_x, leg_y - 4 * S, leg_x + 8 * S, leg_y + 4 * S], fill=col)
        else:
            leg_x -= 18 * S
            draw.line([(leg_x, leg_y), (leg_x + 13 * S, leg_y)], fill=col, width=3 * S)
        leg_x -= 14 * S

    recent_posts = snapshot.posts[-3:]
    py = fy0 + 38 * S
    if recent_posts:
        for post in recent_posts:
            t_clock = post.time.split()[-1] if post.time else ""
            target_str = (
                " → " + ", ".join(f"@{t}" for t in post.mentions[:2]) if post.mentions else ""
            )
            body_clean = re.sub(r"^(?:@[A-Za-z0-9_-]+\s+)+", "", post.summary).strip() or post.summary
            prefix = f"#{post.seq} {t_clock} @{post.agent}{target_str}: ".replace("  ", " ")
            line_fit = _fit_text(draw, prefix + body_clean, f_small, (W - 2 * PAD) - 40 * S)
            draw.text((PAD + 20 * S, py), line_fit, fill=_TEXT_SECONDARY, font=f_small)
            py += 25 * S
    else:
        draw.text((PAD + 20 * S, py + 8 * S), "留言板暂无帖子。", fill=_TEXT_MUTED, font=f_small)

    # Downsample 2x -> 1x with Lanczos for crisp anti-aliasing
    final_img = img.resize((W // S, H // S), Image.Resampling.LANCZOS)
    buf = io.BytesIO()
    final_img.save(buf, format="PNG", optimize=True)
    return buf.getvalue()
