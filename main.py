from __future__ import annotations

import argparse
import os
import re
import sys
from pathlib import Path

from gnw_lite.engine import GNWEngine
from gnw_lite.attention import (
    USER_SIM_FLOOR,
    DEFAULT_MAX_DAILY_EMBED_CALLS,
    AttentionEngine,
    RerankEmbeddingScorer,
    resolve_scorer,
)
from gnw_lite.llm import (
    DEFAULT_SEED_GOAL,
    SYSTEM_PERSONA_V153,
    BaseLLMAdapter,
    OpenAICompatAdapter,
    ScriptedMockAdapter,
)
from gnw_lite.models import (
    Record,
    RecordKind,
    VirtualClock,
    compute_bg_cooldown_until,
    epoch_to_iso,
)
from gnw_lite.store import GNWStore

_DURATION_RE = re.compile(r"^(\d+(?:\.\d+)?)\s*([smhd])$", re.IGNORECASE)


def parse_duration_seconds(raw: str) -> float:
    match = _DURATION_RE.match(raw.strip())
    if not match:
        raise ValueError(f"无效时间格式 '{raw}'，请使用如 30m / 2h / 1d / 90s")
    val = float(match.group(1))
    unit = match.group(2).lower()
    scale = {"s": 1.0, "m": 60.0, "h": 3600.0, "d": 86400.0}[unit]
    return val * scale


def print_help() -> None:
    print(
        "\n可用调试命令:\n"
        "  /advance <时长>           推进虚拟时钟（例: /advance 30m, /advance 2h, /advance 1d）\n"
        "  /tick [次数]              按 60s/次 步进触发后台巡检（例: /tick 60 模拟巡检 1 小时）\n"
        "  /inspect                  查看当前工作空间、槽位、待播队列与所有活跃事实/任务状态\n"
        "  /goal <新目标>            直接修改 current_goal（便于调试后台打捞）\n"
        "  /add_fact <内容>          手动注入一条 48h 前的沉睡旧事实（importance=0.85）\n"
        "  /add_task <时长> <内容>   手动注入一条将于 <时长> 后截止的待办任务（例: /add_task 2h 交飞控报告）\n"
        "  /logs [条数]              查看最近 N 条 ignition_log 审计记录（默认 10 条）\n"
        "  /help                     显示本帮助\n"
        "  /quit                     退出\n"
    )


def print_inspect(store: GNWStore, session_id: str, now_epoch: float) -> None:
    ws = store.get_or_create_workspace(session_id)
    daily_bg = store.count_bg_broadcasts_in_window(session_id, now_epoch - 24 * 3600, now_epoch)
    print("\n================ Workspace 透视 ================")
    print(f"当前虚拟时间 : {epoch_to_iso(now_epoch)}")
    print(f"Version / 点火: v{ws.version} | total_ignitions={ws.ignition_count} | 24h_bg={daily_bg}/8")
    print(f"current_goal : {ws.current_goal}")
    print(f"next_focus   : {ws.next_focus}")
    print(f"active_slots ({len(ws.active_slots)}/3):")
    for s in ws.active_slots:
        print(f"  - [{s.record_id}] ({s.kind.value}, score={s.score:.3f}) {s.content}")
    print(f"pending_bg_queue ({len(ws.pending_bg_queue)}/5):")
    for q in ws.pending_bg_queue:
        print(f"  - [{q.record_id}] score={q.score:.3f} source_goal='{q.source_goal}' | {q.content}")

    memories = store.list_active_memories(session_id)
    print(f"active_memories ({len(memories)}):")
    for m in memories:
        if m.kind == RecordKind.TASK:
            due_str = epoch_to_iso(m.due_at) if m.due_at else "无"
            print(
                f"  - [TASK {m.id}] imp={m.importance:.2f} due={due_str} "
                f"reminded={m.reminder_count} cd={m.is_alarm_in_cooldown(now_epoch)} | {m.content}"
            )
        else:
            cd_until = compute_bg_cooldown_until(m.last_surfaced_at, m.bg_surface_count)
            cd_str = epoch_to_iso(cd_until) if cd_until > 0 else "无"
            print(
                f"  - [FACT {m.id}] imp={m.importance:.2f} bg_cnt={m.bg_surface_count} "
                f"cd_until={cd_str} | {m.content}"
            )
    print("================================================\n")


def build_adapter(args: argparse.Namespace) -> BaseLLMAdapter:
    if args.mode == "mock":
        return ScriptedMockAdapter()
    return OpenAICompatAdapter(
        base_url=args.base_url,
        api_key=args.api_key,
        model_name=args.model,
        temperature=args.temperature,
    )


def _ensure_utf8_stdio() -> None:
    for stream in (sys.stdin, sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            try:
                stream.reconfigure(encoding="utf-8", errors="replace")
            except Exception:
                pass


def main() -> None:
    _ensure_utf8_stdio()
    parser = argparse.ArgumentParser(description="GNW-Lite v1.5.3 (Violet Evergarden) 交互与调试终端")
    parser.add_argument("--mode", choices=["mock", "openai"], default="mock", help="模型适配器模式")
    parser.add_argument("--db", default="data/gnw_cli.db", help="SQLite 数据库文件路径")
    parser.add_argument("--session", default="default", help="会话 ID")
    parser.add_argument("--model", default="deepseek-chat", help="OpenAI 兼容接口模型名")
    parser.add_argument("--base-url", default=None, help="API Base URL（默认读取 GNW_LLM_BASE_URL）")
    parser.add_argument("--api-key", default=None, help="API Key（默认读取 GNW_LLM_API_KEY）")
    parser.add_argument("--temperature", type=float, default=0.3, help="采样温度")
    parser.add_argument(
        "--scorer",
        choices=["auto", "lexical", "embedding", "rerank"],
        default="auto",
        help="召回打分器：auto=有向量凭证走向量否则降级词面；lexical=强制词面；"
             "embedding=强制向量（车道一 M1）；rerank=向量粗排+精排（车道三 AND 门禁）",
    )
    parser.add_argument("--embed-floor", type=float, default=USER_SIM_FLOOR, dest="embed_floor")
    parser.add_argument(
        "--embed-max-calls", type=int, default=DEFAULT_MAX_DAILY_EMBED_CALLS, dest="embed_max_calls"
    )
    parser.add_argument(
        "--rerank-max-calls", type=int, default=300, dest="rerank_max_calls",
        help="车道三精排每日请求上限（默认 300）",
    )
    args = parser.parse_args()

    clock = VirtualClock()
    store = GNWStore(Path(args.db), clock=clock)
    adapter = build_adapter(args)
    try:
        scorer, effective_scorer, banner = resolve_scorer(
            args.scorer,
            clock=clock,
            min_sim_floor=args.embed_floor,
            max_daily_calls=args.embed_max_calls,
            max_daily_rerank_calls=args.rerank_max_calls,
            rerank_api_key=os.getenv("GNW_RERANK_API_KEY") or os.getenv("GNW_EMBED_API_KEY"),
        )
    except RuntimeError as exc:
        print(f"[配置错误] {exc}", file=sys.stderr)
        raise SystemExit(2) from exc
    if banner:
        print(banner)
    if isinstance(scorer, RerankEmbeddingScorer):
        canary = scorer.run_canary_probe()
        if canary.get("ok"):
            print(f"[金丝雀] 精排服务正常：正例 {canary['positive']:.3f} >= 0.046，"
                  f"负例 {canary['negative']:.3f} < 0.02")
        else:
            print(f"[金丝雀] 精排不可用，后台轨已静默：{canary.get('reason') or canary}", file=sys.stderr)
    engine = GNWEngine(
        store,
        adapter,
        attention=AttentionEngine(scorer=scorer),
        persona=SYSTEM_PERSONA_V153,
        default_seed_goal=DEFAULT_SEED_GOAL,
    )
    store.get_or_create_workspace(args.session, seed_goal=DEFAULT_SEED_GOAL)

    print(f"GNW-Lite v1.5.3 已启动 | mode={args.mode} | model={adapter.model_name} | scorer={effective_scorer} | db={args.db}")
    print(f"当前虚拟时间: {epoch_to_iso(clock.now())} （输入 /help 查看调试命令）\n")

    while True:
        try:
            raw = input("你 > ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\n已退出。")
            break

        if not raw:
            continue

        if raw.startswith("/"):
            parts = raw.split(maxsplit=2)
            cmd = parts[0].lower()

            if cmd in ("/quit", "/exit"):
                break
            if cmd == "/help":
                print_help()
                continue
            if cmd == "/inspect":
                print_inspect(store, args.session, clock.now())
                continue
            if cmd == "/advance":
                if len(parts) < 2:
                    print("用法: /advance <时长>，例如 /advance 2h")
                    continue
                try:
                    sec = parse_duration_seconds(parts[1])
                    clock.advance(seconds=sec)
                    print(f"[时钟] 已推进 {parts[1]} -> {epoch_to_iso(clock.now())}")
                except ValueError as exc:
                    print(f"[错误] {exc}")
                continue
            if cmd == "/tick":
                steps = 1
                if len(parts) >= 2:
                    try:
                        steps = max(1, int(parts[1]))
                    except ValueError:
                        print("用法: /tick [整数步数]")
                        continue
                ignited_any = False
                for idx in range(steps):
                    if idx > 0:
                        clock.advance(minutes=1)
                    res = engine.tick(args.session)
                    if res.ignited:
                        ignited_any = True
                        tag = "闹钟" if res.track.value == "alarm" else "顺带想起"
                        print(f"\n[{epoch_to_iso(clock.now())} | {tag}] 薇尔莉特 > {res.reply}")
                        if res.xml_fallback:
                            print("  [警告] 本轮 XML 解析重试后仍降级")
                if not ignited_any:
                    print(f"[巡检] 步进 {steps} tick，保持静默（{epoch_to_iso(clock.now())}）")
                continue
            if cmd == "/goal":
                if len(parts) < 2:
                    print("用法: /goal <新目标>")
                    continue
                new_goal = raw[len("/goal") :].strip()
                store.mutate_workspace_with_retry(
                    args.session,
                    lambda w, g=new_goal: w.model_copy(update={"current_goal": g}),
                )
                print(f"[工作台] current_goal 已更新为: {new_goal}")
                continue
            if cmd == "/add_fact":
                content = raw[len("/add_fact") :].strip()
                if not content:
                    print("用法: /add_fact <沉睡旧事实内容>")
                    continue
                old_ts = clock.now() - 48 * 3600
                rec = store.insert_record(
                    Record(
                        session_id=args.session,
                        kind=RecordKind.FACT,
                        content=content,
                        importance=0.85,
                        last_accessed_at=old_ts,
                        created_at=old_ts,
                    )
                )
                print(f"[注入] 已写入 48h 前沉睡事实 [{rec.id}]: {rec.content}")
                continue
            if cmd == "/add_task":
                if len(parts) < 3:
                    print("用法: /add_task <时长> <任务内容>，例如 /add_task 2h 交飞控报告")
                    continue
                try:
                    due_sec = parse_duration_seconds(parts[1])
                except ValueError as exc:
                    print(f"[错误] {exc}")
                    continue
                now = clock.now()
                rec = store.insert_record(
                    Record(
                        session_id=args.session,
                        kind=RecordKind.TASK,
                        content=parts[2].strip(),
                        importance=0.85,
                        due_at=now + due_sec,
                        last_accessed_at=now,
                        created_at=now,
                    )
                )
                print(f"[注入] 已写入任务 [{rec.id}] due={epoch_to_iso(rec.due_at)}: {rec.content}")
                continue
            if cmd == "/logs":
                limit = int(parts[1]) if len(parts) >= 2 and parts[1].isdigit() else 10
                logs = store.list_ignition_logs(args.session)[-limit:]
                for log in logs:
                    print(f"  {epoch_to_iso(log.created_at)} | {log.content} | meta={log.meta}")
                continue

            print(f"未知命令: {cmd}，输入 /help 查看可用命令。")
            continue

        try:
            res = engine.handle_user_input(args.session, raw)
            print(f"薇尔莉特 > {res.reply}")
            if res.slots:
                slot_summary = ", ".join(f"{s.record_id}:{s.score:.2f}" for s in res.slots)
                print(f"  [槽位] {slot_summary}")
            if res.xml_fallback:
                print("  [警告] XML 重试 1 次后仍降级，本轮状态提案未生效")
        except Exception as exc:
            print(f"[调用异常] {exc}", file=sys.stderr)


if __name__ == "__main__":
    main()