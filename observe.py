"""GNW-Lite v1.5.3 轻量观测（只读）

设计约束：
  1. **只读**：sqlite 以 mode=ro 打开，脚本内不存在任何 INSERT/UPDATE/CREATE。
  2. **不建库**：直接读真实日常试跑产生的 db，不生成新库、不改 schema。
  3. **不改公式**：只做聚合与展示，不 import 内核打分逻辑，避免观测行为影响被测对象。

用法：
    python observe.py                          # 默认 data/gnw_cli.db / session=default
    python observe.py --db data/xxx.db --session default
    python observe.py --json data/observe_20261205.json   # 落盘聚合结果，便于跨日对比

观测口径说明：
  - 「一轮」= 一条 ignition_log；`ignited=True` 才真正占用槽位并调用模型。
  - 车道一没有 ignition_log（用户发言走 chat，不写点火日志），故用 dialogue(user) 计数，
    并用紧邻其后的 assistant 回复所在记录估算入槽情况（active_slots 存在 workspace 里，
    只取最新快照，历史轮次的槽位不落盘，这里如实标注为「不可回溯」）。
"""

from __future__ import annotations

import argparse
import json
import sqlite3
import sys
import time
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

# 观测阈值（仅用于给报告打标记，不参与任何判定）
BG_DAILY_BUDGET = 8          # engine.py:34
BG_LANE_DAILY_CAP = 8        # 与上同一常量：车道三 24h 绝对预算
BG_PACE_SECONDS = 30 * 60    # engine.py:33
ALARM_HORIZON_HOURS = 2.0    # engine.py:35
ALARM_COOLDOWN_HOURS = (4.0, 8.0, 16.0)  # models.py:196 compute_alarm_cooldown_hours
FACT_MIN_IMPORTANCE = 0.50   # engine.py FACT_MIN_IMPORTANCE


def _ts(epoch: float | None) -> str:
    if epoch is None:
        return "-"
    return datetime.fromtimestamp(float(epoch), tz=timezone.utc).strftime("%Y-%m-%d %H:%M")


def _pct(n: int, d: int) -> str:
    return f"{n / d * 100:.1f}%" if d else "—"


def _bar(n: int, d: int, width: int = 18) -> str:
    if not d:
        return ""
    fill = int(round(n / d * width))
    return "█" * fill + "·" * (width - fill)


def _head(title: str) -> None:
    print(f"\n{title}\n" + "-" * max(28, len(title) * 2))


def _load(db_path: Path) -> sqlite3.Connection:
    if not db_path.exists():
        raise SystemExit(f"[FATAL] 库不存在: {db_path}")
    conn = sqlite3.connect(f"file:{db_path.as_posix()}?mode=ro", uri=True)
    conn.row_factory = sqlite3.Row
    return conn


def _try_meta(raw: str | None) -> dict[str, Any]:
    if not raw:
        return {}
    try:
        v = json.loads(raw)
        return v if isinstance(v, dict) else {}
    except Exception:
        return {}


def collect(conn: sqlite3.Connection, session: str | None, days: float) -> dict[str, Any]:
    conn.text_factory = lambda b: b.decode("utf-8", errors="replace")
    now = time.time()
    since = now - days * 86400.0

    where_session = "1=1" if not session else "session_id = :sid"
    params = {"sid": session} if session else {}

    total = conn.execute(
        f"SELECT COUNT(*) FROM records WHERE {where_session}", params
    ).fetchone()[0]

    kinds = Counter(
        dict(conn.execute(
            f"SELECT kind, COUNT(*) FROM records WHERE {where_session} GROUP BY kind", params
        ).fetchall())
    )
    status_by_kind: dict[str, Counter] = {}
    for row in conn.execute(
        f"SELECT kind, status, COUNT(*) AS c FROM records WHERE {where_session} GROUP BY kind, status",
        params,
    ):
        status_by_kind.setdefault(row["kind"], Counter())[row["status"]] = row["c"]

    span = conn.execute(
        f"SELECT MIN(created_at), MAX(created_at) FROM records WHERE {where_session}", params
    ).fetchone()

    logs = conn.execute(
        f"""SELECT id, content, created_at, meta_json FROM records
            WHERE {where_session} AND kind = 'ignition_log'
            ORDER BY created_at""",
        params,
    ).fetchall()

    track_stat: dict[str, dict[str, Any]] = {}
    idle_reasons: Counter = Counter()
    xml_fallback = 0
    models_seen: Counter = Counter()
    bg_slots: Counter = Counter()
    bg_daily: Counter = Counter()
    created_mem_via_log = 0
    invalidated_total = 0
    completed_total = 0
    for r in logs:
        meta = _try_meta(r["meta_json"])
        track = str(meta.get("track", "?"))
        st = track_stat.setdefault(track, {"turns": 0, "ignited": 0, "idle": 0})
        st["turns"] += 1
        if meta.get("ignited"):
            st["ignited"] += 1
            if meta.get("xml_fallback"):
                xml_fallback += 1
            mn = meta.get("model_name")
            if mn:
                models_seen[str(mn)] += 1
            for rid in meta.get("slot_ids") or []:
                if track == "background":
                    bg_slots[str(rid)] += 1
            created_mem_via_log += len(meta.get("created_memory_ids") or [])
            invalidated_total += len(meta.get("invalidated_ids") or [])
            completed_total += len(meta.get("completed_task_ids") or [])
            if track == "background" and r["created_at"] >= since:
                day = datetime.fromtimestamp(float(r["created_at"]), tz=timezone.utc).strftime("%m-%d")
                bg_daily[day] += 1
        else:
            st["idle"] += 1
            idle_reasons[str(meta.get("reason", "?"))] += 1

    # 车道一：用户发言（dialogue.user）
    user_turns = conn.execute(
        f"""SELECT COUNT(*) FROM records
            WHERE {where_session} AND kind='dialogue'
              AND json_extract(meta_json,'$.role')='user'""",
        params,
    ).fetchone()[0]
    user_recent = conn.execute(
        f"""SELECT COUNT(*) FROM records
            WHERE {where_session} AND kind='dialogue'
              AND json_extract(meta_json,'$.role')='user' AND created_at >= :since""",
        {**params, "since": since},
    ).fetchone()[0]

    # 记忆库健康度
    facts = conn.execute(
        f"""SELECT importance, last_accessed_at, created_at, meta_json
            FROM records WHERE {where_session} AND kind='fact' AND status='active'""",
        params,
    ).fetchall()
    no_emb = 0
    imp_hist = Counter()
    never_touched = 0
    ages_h: list[float] = []
    for r in facts:
        m = _try_meta(r["meta_json"])
        if not m.get("embedding"):
            no_emb += 1
        imp_hist[round(float(r["importance"] or 0.0), 1)] += 1
        if r["last_accessed_at"] is None or r["last_accessed_at"] <= (r["created_at"] or 0) + 1e-6:
            never_touched += 1
        if r["created_at"]:
            ages_h.append((now - float(r["created_at"])) / 3600.0)

    # 车道二：欠账与完成
    tasks_active = conn.execute(
        f"""SELECT COUNT(*) FROM records
            WHERE {where_session} AND kind='task' AND status='active'""",
        params,
    ).fetchone()[0]
    overdue = conn.execute(
        f"""SELECT COUNT(*) FROM records
            WHERE {where_session} AND kind='task' AND status='active'
              AND due_at IS NOT NULL AND due_at < :now""",
        {**params, "now": now},
    ).fetchone()[0]
    due_soon = conn.execute(
        f"""SELECT COUNT(*) FROM records
            WHERE {where_session} AND kind='task' AND status='active'
              AND due_at IS NOT NULL AND due_at >= :now AND due_at < :hi""",
        {**params, "now": now, "hi": now + ALARM_HORIZON_HOURS * 3600},
    ).fetchone()[0]
    tasks_done = conn.execute(
        f"SELECT COUNT(*) FROM records WHERE {where_session} AND kind='task' AND status='done'",
        params,
    ).fetchone()[0]
    tasks_sup = conn.execute(
        f"SELECT COUNT(*) FROM records WHERE {where_session} AND kind='task' AND status='superseded'",
        params,
    ).fetchone()[0]

    # 写入门禁：审计日志条数（content 固定串）
    guard = conn.execute(
        f"""SELECT COUNT(*) FROM records
            WHERE {where_session} AND kind='ignition_log'
              AND content LIKE 'write_guard:%'""",
        params,
    ).fetchone()[0]

    # 队列丢弃
    disc = Counter()
    for r in conn.execute(
        f"""SELECT meta_json FROM records
            WHERE {where_session} AND kind='ignition_log'
              AND json_extract(meta_json,'$.discard_reason') IS NOT NULL""",
        params,
    ):
        disc[str(_try_meta(r["meta_json"]).get("discard_reason"))] += 1

    workspace = conn.execute(
        f"""SELECT session_id, current_goal, next_focus_json, pending_bg_queue_json,
                   ignition_count, last_ignition_at, version
            FROM workspace WHERE {where_session}""" if not session else
        """SELECT session_id, current_goal, next_focus_json, pending_bg_queue_json,
                   ignition_count, last_ignition_at, version
            FROM workspace WHERE session_id = :sid""",
        params,
    ).fetchall()

    return {
        "db": str(conn.execute("PRAGMA database_list").fetchone()[2]),
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "window_days": days,
        "session_filter": session,
        "totals": {
            "records": total,
            "kinds": dict(kinds),
            "status_by_kind": {k: dict(v) for k, v in status_by_kind.items()},
            "span_utc": [ _ts(span[0]), _ts(span[1]) ] if span and span[0] else ["-", "-"],
        },
        "tracks": track_stat,
        "idle_reasons": dict(idle_reasons),
        "xml_fallback": xml_fallback,
        "models": dict(models_seen),
        "lane1": {"user_turns": user_turns, "user_turns_window": user_recent},
        "lane2": {
            "tasks_active": tasks_active,
            "tasks_done": tasks_done,
            "tasks_superseded": tasks_sup,
            "overdue": overdue,
            "due_in_horizon": due_soon,
            "completed_via_alarm": completed_total,
            "invalidated_via_alarm_or_bg": invalidated_total,
        },
        "lane3": {
            "bg_broadcasts": track_stat.get("background", {}).get("ignited", 0),
            "bg_by_day": dict(bg_daily),
            "daily_budget": BG_DAILY_BUDGET,
            "distinct_surfaced": len(bg_slots),
            "repeat_surfaced_top": bg_slots.most_common(5),
            "discard_reasons": dict(disc),
            "created_memory_via_log": created_mem_via_log,
        },
        "memory_health": {
            "active_facts": len(facts),
            "missing_embedding": no_emb,
            "never_touched": never_touched,
            "importance_hist": {str(k): v for k, v in sorted(imp_hist.items())},
            "age_hours_median": round(sorted(ages_h)[len(ages_h) // 2], 1) if ages_h else None,
        },
        "write_guard": {"blocked_fact_low_importance": guard},
        "workspace": [
            {
                "session_id": w["session_id"],
                "goal": w["current_goal"],
                "next_focus": json.loads(w["next_focus_json"] or "[]"),
                "pending_bg_queue": len(json.loads(w["pending_bg_queue_json"] or "[]")),
                "ignition_count": w["ignition_count"],
                "last_ignition": _ts(w["last_ignition_at"]),
                "version": w["version"],
            }
            for w in workspace
        ],
    }


def render(d: dict[str, Any]) -> None:
    print(f"\nGNW-Lite v1.5.3 观测报告  |  {d['db']}")
    print(f"生成时间(UTC) {d['generated_at'][:19]}  |  窗口 {d['window_days']} 天"
          f"  |  会话过滤 {d['session_filter'] or '全部'}")

    t = d["totals"]
    _head("0. 规模")
    print(f"记录总数 {t['records']}   时间跨度 {t['span_utc'][0]} → {t['span_utc'][1]} (UTC)")
    print("  按类型: " + "  ".join(f"{k}={v}" for k, v in sorted(t["kinds"].items())))
    for k, v in sorted(t["status_by_kind"].items()):
        if k in ("ignition_log",):
            continue
        print(f"  {k:<12}" + "  ".join(f"{s}={c}" for s, c in sorted(v.items())))

    _head("1. 三轨")
    for track in ("user_input", "alarm", "background"):
        st = d["tracks"].get(track) or {"turns": 0, "ignited": 0, "idle": 0}
        turns = st["turns"]
        print(f"  {track:<11} 轮次 {turns:>3}  点火 {st['ignited']:>3} ({_pct(st['ignited'], turns)})  "
              f"静默 {st['idle']:>3}  {_bar(st['ignited'], turns)}")
    if d["idle_reasons"]:
        ranked = sorted(d["idle_reasons"].items(), key=lambda kv: (-kv[1], kv[0]))
        print("  静默原因: " + "  ".join(f"{k}={v}" for k, v in ranked))
    if d["models"]:
        print("  实际返回模型: " + "  ".join(f"{k}×{v}" for k, v in d["models"].items()))
    print(f"  XML 回退: {d['xml_fallback']} 次 ({_pct(d['xml_fallback'], max(1, sum(v['ignited'] for v in d['tracks'].values())))})")

    l1, l2, l3 = d["lane1"], d["lane2"], d["lane3"]
    _head("2. 车道一（用户发言）")
    print(f"  用户发言 {l1['user_turns']} 条（窗口内 {l1['user_turns_window']}）")
    print("  ※ 每轮入槽明细不落库（只有 workspace 最新快照），故此处不做 Hit@3 推算")

    _head("3. 车道二（任务到期）")
    print(f"  活跃任务 {l2['tasks_active']}  |  已完成 {l2['tasks_done']}  |  已作废 {l2['tasks_superseded']}")
    print(f"  当前欠账(due_at 已过仍 active) {l2['overdue']}   "
          f"未来 {ALARM_HORIZON_HOURS:.0f}h 内到期 {l2['due_in_horizon']}")
    print(f"  经闹钟标记完成 {l2['completed_via_alarm']} 次 | 作废(闹钟/后台) {l2['invalidated_via_alarm_or_bg']} 条")
    print(f"  冷却规则: {ALARM_COOLDOWN_HOURS[0]:.0f}h→{ALARM_COOLDOWN_HOURS[1]:.0f}h→"
          f"{ALARM_COOLDOWN_HOURS[2]:.0f}h 指数退避（上限 {ALARM_COOLDOWN_HOURS[2]:.0f}h）")

    _head("4. 车道三（空闲联想）")
    print(f"  后台播报 {l3['bg_broadcasts']} 次 | 触达不同记忆 {l3['distinct_surfaced']} 条")
    if l3["bg_by_day"]:
        for day, n in sorted(l3["bg_by_day"].items()):
            flag = " ⚠接近预算" if n >= l3["daily_budget"] else ""
            print(f"    {day}  {n:>2}/{l3['daily_budget']}  {_bar(n, l3['daily_budget'], 10)}{flag}")
    if l3["repeat_surfaced_top"]:
        print("  反复播报 Top: " + "  ".join(f"{k}×{v}" for k, v in l3["repeat_surfaced_top"]))
    if l3["discard_reasons"]:
        print("  队列丢弃: " + "  ".join(f"{k}={v}" for k, v in sorted(l3["discard_reasons"].items())))

    _head("5. 记忆库健康度")
    mh = d["memory_health"]
    print(f"  活跃 fact {mh['active_facts']} 条 | 缺向量 {mh['missing_embedding']} 条 "
          f"| 从未被召回 {mh['never_touched']} 条 | 年龄中位 {mh['age_hours_median']} h")
    if mh["importance_hist"]:
        print("  重要性分布: " + "  ".join(f"{k}→{v}" for k, v in mh["importance_hist"].items()))

    _head("6. 写入门禁")
    wg = d["write_guard"]
    print(f"  被拦截的低重要度 fact: {wg['blocked_fact_low_importance']} 条 "
          f"(阈值 importance < {FACT_MIN_IMPORTANCE:.2f})")

    _head("7. 工作区快照")
    shown = d["workspace"][:8]
    for w in shown:
        print(f"  [{w['session_id']}] goal={w['goal']!r}")
        print(f"    next_focus={w['next_focus']}  bg_queue={w['pending_bg_queue']}  "
              f"点火累计={w['ignition_count']}  最后点火={w['last_ignition']}  ver={w['version']}")
    if not d["workspace"]:
        print("  （无工作区记录）")
    elif len(d["workspace"]) > len(shown):
        print(f"  … 另有 {len(d['workspace']) - len(shown)} 个工作区未显示")

    print()


def main() -> int:
    ap = argparse.ArgumentParser(description="GNW-Lite v1.5.3 轻量观测（只读）")
    ap.add_argument("--db", default="data/gnw_cli.db", help="SQLite 文件路径")
    ap.add_argument("--session", default=None, help="只统计某一会话（默认全部）")
    ap.add_argument("--days", type=float, default=7.0, help="按日聚合的窗口天数（默认 7）")
    ap.add_argument("--json", default=None, help="把聚合结果写到该路径，便于跨日对比")
    args = ap.parse_args()

    conn = _load(Path(args.db))
    try:
        data = collect(conn, args.session, args.days)
    finally:
        conn.close()

    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:
        pass
    render(data)

    if args.json:
        out = Path(args.json)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"[saved] {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
