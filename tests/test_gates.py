from __future__ import annotations

import math
from pathlib import Path

import pytest

from gnw_lite.attention import AttentionEngine, compute_lexical_relevance, text_similarity
from gnw_lite.engine import GNWEngine
from gnw_lite.llm import BroadcastContext, ScriptedMockAdapter
from gnw_lite.models import (
    MemoryProposal,
    Record,
    RecordKind,
    RecordStatus,
    TrackType,
    VirtualClock,
    WorkspaceUpdateProposal,
)
from gnw_lite.store import GNWStore


@pytest.fixture
def clock() -> VirtualClock:
    return VirtualClock(initial_epoch=1_767_225_600.0)


@pytest.fixture
def store(tmp_path: Path, clock: VirtualClock) -> GNWStore:
    return GNWStore(tmp_path / "gates.db", clock=clock)


def _calc_bg_score(rel: float, importance: float, *, novelty: float = 1.0, urgency: float = 0.20) -> float:
    return math.sqrt(rel) * (0.35 * novelty + 0.45 * importance + 0.20 * urgency)


def test_gate1_timely_alarm_coverage_and_local_batch_accounting(store: GNWStore, clock: VirtualClock) -> None:
    """门禁 1（截止前独立闹钟覆盖率 >= 90%，验证同 Tick 5 并发任务的局部记账与下 Tick 补播）。"""
    adapter = ScriptedMockAdapter()
    engine = GNWEngine(store, adapter)
    sid = "s_gate1"
    t0 = clock.now()

    all_tasks: list[Record] = []
    concurrent_due = t0 + 10 * 3600
    for i in range(5):
        all_tasks.append(
            store.insert_record(
                Record(
                    session_id=sid,
                    kind=RecordKind.TASK,
                    content=f"并发截止任务_{i}",
                    importance=0.9 - i * 0.05,
                    due_at=concurrent_due,
                    last_accessed_at=t0,
                    created_at=t0 + i,
                )
            )
        )

    for j in range(5):
        due = t0 + (3 + j * 4) * 3600
        all_tasks.append(
            store.insert_record(
                Record(
                    session_id=sid,
                    kind=RecordKind.TASK,
                    content=f"独立截止任务_{j}",
                    importance=0.8,
                    due_at=due,
                    last_accessed_at=t0,
                    created_at=t0,
                )
            )
        )

    first_reminded_at: dict[str, float] = {}
    for _ in range(1440):
        res = engine.tick(sid)
        if res.ignited and res.track == TrackType.ALARM:
            for slot in res.slots:
                first_reminded_at.setdefault(slot.record_id, clock.now())
        clock.advance(minutes=1)

    timely_hits = 0
    for task in all_tasks:
        assert task.due_at is not None
        win_start = max(task.created_at, task.due_at - 2 * 3600)
        reminded = first_reminded_at.get(task.id)
        if reminded is not None and win_start <= reminded <= task.due_at:
            timely_hits += 1

    assert timely_hits / len(all_tasks) >= 0.90
    assert timely_hits == 10


def test_gate2_dormant_fact_recall_via_persistent_queue(store: GNWStore, clock: VirtualClock) -> None:
    """
    门禁 2（沉睡旧事实召回率 >= 85%，含刺激前置公式自检）：
    8 组严格手工复算的 (fact, goal) 对，每组 6 字目标命中 4/5 Bigram -> R=0.80, S=0.6909 >= 0.65。
    """
    adapter = ScriptedMockAdapter()
    engine = GNWEngine(store, adapter)
    sid = "s_gate2"
    t0 = clock.now()

    topics = [
        ("飞控参数整定记录滤波延迟", "调飞控参数整"),
        ("串口中断缓冲需防溢出丢包", "改串口中断缓"),
        ("锂电低温内阻补偿表格未校", "测锂电低温内"),
        ("雷达点云分割阈值偏高误滤", "看雷达点云分"),
        ("机械臂逆解奇异点需加阻尼", "算机械臂逆解"),
        ("光流里程计特征匹配漂移大", "查光流里程计"),
        ("跳频数传协议帧头校验报错", "写跳频数传协"),
        ("遥测日志压缩二进制头错位", "修遥测日志压"),
    ]

    fact_ids: list[str] = []
    for fact_text, goal_text in topics:
        rec = store.insert_record(
            Record(
                session_id=sid,
                kind=RecordKind.FACT,
                content=fact_text,
                importance=0.85,
                last_accessed_at=t0 - 48 * 3600,
                created_at=t0 - 48 * 3600,
            )
        )
        # 刺激前置公式断言：拒绝目测叙述，确保真实达到点火线
        rel = compute_lexical_relevance(goal_text, rec)
        score = _calc_bg_score(rel, rec.importance)
        assert math.isclose(rel, 0.80, abs_tol=1e-9), f"{goal_text} vs {fact_text} -> R={rel}"
        assert score >= 0.65, f"刺激低于点火线: S={score}"
        fact_ids.append(rec.id)

    recalled_ids: list[str] = []
    max_queue_seen = 0

    for minute in range(360):
        if minute % 15 == 0 and (minute // 15) < len(topics):
            next_goal = topics[minute // 15][1]
            store.mutate_workspace_with_retry(
                sid,
                lambda w, g=next_goal: w.model_copy(update={"current_goal": g}),
            )
        res = engine.tick(sid)
        ws = store.get_or_create_workspace(sid)
        max_queue_seen = max(max_queue_seen, len(ws.pending_bg_queue))
        if res.ignited and res.track == TrackType.BACKGROUND:
            recalled_ids.extend(s.record_id for s in res.slots)
        clock.advance(minutes=1)

    assert max_queue_seen == 4
    assert len(set(recalled_ids)) == 8
    assert len(set(recalled_ids)) / len(fact_ids) >= 0.85


def test_gate3_half_open_24h_anti_runaway_and_budget_invariants(store: GNWStore, clock: VirtualClock) -> None:
    """
    门禁 3（半开 [t0, t0+24h) 防自激、持久化习惯化与绝对预算不变式）：
    12 条实测 R=1.0, S=0.795 >= 0.65 且尾部正交的高分事实 + 1 个未响应闹钟。
    同时断言上限（防自激）与下限（必须真实触顶，杜绝零点火空转假绿）。
    """
    adapter = ScriptedMockAdapter()
    engine = GNWEngine(store, adapter)
    sid = "s_gate3"
    t0 = clock.now()

    goal = "季度研发报"
    store.get_or_create_workspace(sid, seed_goal=goal)

    fact_contents = [
        "季度研发报补充风洞升阻比实测原始曲线数据",
        "季度研发报核对无刷电调温升与散热片规格",
        "季度研发报更新碳纤维机臂疲劳破坏测试表",
        "季度研发报复盘视觉避障夜间低照度误检率",
        "季度研发报整理北斗双天线航向角静态误差",
        "季度研发报确认图传链路远距遮挡丢帧阈值",
        "季度研发报汇总固态电池循环充放衰减清单",
        "季度研发报修订地面站航线规划紧急返航逻辑",
        "季度研发报归档舵机力矩裕量与齿轮磨损记录",
        "季度研发报排查惯导模块振动隔离海绵老化",
        "季度研发报验证降落伞开伞延时气压计触发",
        "季度研发报核算整机空载起飞重量超标明细",
    ]
    for i, text in enumerate(fact_contents):
        rec = store.insert_record(
            Record(
                session_id=sid,
                kind=RecordKind.FACT,
                content=text,
                importance=0.90,
                last_accessed_at=t0 - 72 * 3600,
                created_at=t0 - 72 * 3600 + i,
            )
        )
        rel = compute_lexical_relevance(goal, rec)
        score = _calc_bg_score(rel, rec.importance)
        assert math.isclose(rel, 1.0, abs_tol=1e-9)
        assert score >= 0.65

    alarm_task = store.insert_record(
        Record(
            session_id=sid,
            kind=RecordKind.TASK,
            content="提交季度研发总结初稿",
            importance=0.95,
            due_at=t0 + 1800,
            last_accessed_at=t0,
            created_at=t0,
        )
    )

    bg_counts: dict[str, int] = {}
    alarm_count = 0
    total_bg_broadcasts = 0

    for _ in range(1440):
        before_calls = len(adapter.call_history)
        res = engine.tick(sid)
        after_calls = len(adapter.call_history)
        assert (after_calls - before_calls) <= 1

        if res.ignited and res.track == TrackType.BACKGROUND:
            total_bg_broadcasts += 1
            for s in res.slots:
                bg_counts[s.record_id] = bg_counts.get(s.record_id, 0) + 1
        elif res.ignited and res.track == TrackType.ALARM:
            if any(s.record_id == alarm_task.id for s in res.slots):
                alarm_count += 1
        clock.advance(minutes=1)

    # 正向触顶断言（堵死“后台轨道全死也能通过”的空转漏洞）
    assert total_bg_broadcasts == 8
    assert len(bg_counts) == 8
    assert alarm_count == 3
    # 负向防自激上限不变式
    assert all(cnt <= 1 for cnt in bg_counts.values())
    assert total_bg_broadcasts <= 8
    assert alarm_count <= 3


def test_gate4a_exact_lexical_relevance_unit_assertions(clock: VirtualClock) -> None:
    """门禁 4a（R_i 精确值单元测试，误差 < 1e-9，含停用词清洗、部分重合与单字退化）。"""
    t0 = clock.now()
    rec_flight = Record(
        session_id="s4",
        kind=RecordKind.FACT,
        content="周五提交电赛飞控代码",
        last_accessed_at=t0,
        created_at=t0,
    )
    rec_cat = Record(
        session_id="s4",
        kind=RecordKind.FACT,
        content="家里养了一只橘猫",
        last_accessed_at=t0,
        created_at=t0,
    )

    assert math.isclose(compute_lexical_relevance("电赛的飞控代码", rec_flight), 1.0, abs_tol=1e-9)
    assert math.isclose(compute_lexical_relevance("周五提交英语作文代码", rec_flight), 4.0 / 9.0, abs_tol=1e-9)
    assert math.isclose(compute_lexical_relevance("猫呢？", rec_cat), 1.0, abs_tol=1e-9)
    assert math.isclose(compute_lexical_relevance("狗呢？", rec_cat), 0.0, abs_tol=1e-9)
    assert math.isclose(compute_lexical_relevance("的了吗呢", rec_cat), 0.0, abs_tol=1e-9)


def test_gate5a_mmr_negation_exemption_and_reachable_override_with_xml_retry(
    store: GNWStore,
    clock: VirtualClock,
) -> None:
    """
    门禁 5a（词面可达场景下的完整覆盖链路 + MMR 0.45 否定豁免 + XML 重试 1 次恢复）：
    1. 验证 MMR 对高相似重复项硬跳过，但对带否定词的高相似反转项放行同台；
    2. 验证 2 分钟内词面可达改口（R=0.50）触发畸形 XML 自动重试 1 次并成功将旧偏好标为 superseded。
    """
    sid = "s_gate5a"
    t0 = clock.now()
    attention = AttentionEngine()

    rec_old = store.insert_record(
        Record(
            session_id=sid,
            kind=RecordKind.FACT,
            content="用户平时喜欢吃川味火锅",
            importance=0.85,
            last_accessed_at=t0,
            created_at=t0,
        )
    )
    rec_dup = store.insert_record(
        Record(
            session_id=sid,
            kind=RecordKind.FACT,
            content="用户平时喜欢吃川味火锅店",
            importance=0.80,
            last_accessed_at=t0 + 60,
            created_at=t0 + 60,
        )
    )
    rec_neg = store.insert_record(
        Record(
            session_id=sid,
            kind=RecordKind.FACT,
            content="用户不再喜欢吃川味火锅",
            importance=0.80,
            last_accessed_at=t0 + 120,
            created_at=t0 + 120,
        )
    )

    # 前置相似度断言：dup 与 neg 均 >= 0.45 硬门控线
    assert text_similarity(rec_old.content, rec_dup.content) >= 0.45
    assert text_similarity(rec_old.content, rec_neg.content) >= 0.45

    clock.advance(minutes=2)
    scored = attention.score_user_candidates(store, sid, "川味火锅偏好", clock.now())
    mmr_slots = attention.select_user_slots_mmr(scored, max_slots=3)
    mmr_ids = {s.record_id for s in mmr_slots}
    assert rec_old.id in mmr_ids
    assert rec_neg.id in mmr_ids      # 命中否定词“不”，豁免 0.45 硬跳过
    assert rec_dup.id not in mmr_ids  # 纯冗余重复，被 0.45 硬跳过

    # 端到端 2 分钟内改口作废 + 畸形 XML 重试恢复
    query = "医生让我别吃川味火锅了"
    assert math.isclose(compute_lexical_relevance(query, rec_old), 0.50, abs_tol=1e-9)

    def _scripted_handler(ctx: BroadcastContext) -> str:
        targets = [s.record_id for s in ctx.slots if s.record_id == rec_old.id]
        prop = WorkspaceUpdateProposal(
            invalidate_ids=targets,
            memory_candidates=[
                MemoryProposal(kind="fact", content="医生叮嘱别吃川味火锅", importance=0.90)
            ],
        )
        return f"<workspace_update>\n{prop.model_dump_json()}\n</workspace_update>\n好呀，身体要紧，我把之前爱吃川味火锅那条划掉了。"

    adapter = ScriptedMockAdapter(handler=_scripted_handler, inject_malformed_once=True)
    engine = GNWEngine(store, adapter)
    res = engine.handle_user_input(sid, query)

    assert res.ignited is True
    assert res.xml_fallback is False
    assert len(adapter.call_history) == 2
    assert any(s.record_id == rec_old.id for s in res.slots)
    refreshed = store.get_record(rec_old.id)
    assert refreshed is not None and refreshed.status == RecordStatus.SUPERSEDED


@pytest.mark.xfail(
    strict=True,
    reason="v1.5.1 已知词面架构限制：单字实体反转（吃辣 vs 戒辣）零 Bigram 交集导致 R=0 死锁，待 v1.5.2 规格裁定",
)
def test_gate5b_known_limit_zero_bigram_single_char_negation(store: GNWStore, clock: VirtualClock) -> None:
    """
    门禁 5b（诚实边界记录）：
    旧记忆“用户特别喜欢吃辣”与 2 分钟后改口“哦不对，医生让我戒辣了”在 Bigram 层交集为 0，
    旧记忆无法进入槽位，导致 invalidate_ids 不可达。
    """
    sid = "s_gate5b"
    t0 = clock.now()
    old_pref = store.insert_record(
        Record(
            session_id=sid,
            kind=RecordKind.FACT,
            content="用户特别喜欢吃辣",
            keywords=["饮食偏好", "辣"],
            importance=0.85,
            last_accessed_at=t0,
            created_at=t0,
        )
    )
    query = "哦不对，医生让我戒辣了"
    assert compute_lexical_relevance(query, old_pref) == 0.0

    def _handler(ctx: BroadcastContext) -> str:
        targets = [s.record_id for s in ctx.slots if s.record_id == old_pref.id]
        prop = WorkspaceUpdateProposal(invalidate_ids=targets)
        return f"<workspace_update>\n{prop.model_dump_json()}\n</workspace_update>\n好的，记下了。"

    engine = GNWEngine(store, ScriptedMockAdapter(handler=_handler))
    clock.advance(minutes=2)
    engine.handle_user_input(sid, query)

    updated = store.get_record(old_pref.id)
    assert updated is not None and updated.status == RecordStatus.SUPERSEDED


def test_gate3b_multiday_exponential_habituation_backoff(store: GNWStore, clock: VirtualClock) -> None:
    """
    补充覆盖门禁 3 跨天缺口：
    连续仿真 15 天（360h），每次后台播报后刻意冲刷 6 条无关自主对话使 C_i 恢复 1.0，
    验证持久化退避严格遵循 24h -> 48h -> 96h -> 168h(7天封顶)，精确在 0, 24, 72, 168, 336h 点火。
    """
    from gnw_lite.models import DialogueRole

    adapter = ScriptedMockAdapter()
    engine = GNWEngine(store, adapter)
    sid = "s_gate3b_multiday"
    t0 = clock.now()

    goal = "飞控姿态解算"
    store.get_or_create_workspace(sid, seed_goal=goal)
    fact = store.insert_record(
        Record(
            session_id=sid,
            kind=RecordKind.FACT,
            content="电赛飞控姿态解算卡尔曼滤波调参记录",
            importance=0.90,
            last_accessed_at=t0 - 72 * 3600,
            created_at=t0 - 72 * 3600,
        )
    )
    assert math.isclose(compute_lexical_relevance(goal, fact), 1.0, abs_tol=1e-9)

    triggered_hours: list[int] = []
    flush_seq = 0
    for hour in range(360):
        res = engine.tick(sid)
        if res.ignited and res.track == TrackType.BACKGROUND:
            triggered_hours.append(hour)
            # 冲刷 6 条无关自主消息，剥离滑动窗口新颖度保护，纯测持久化指数退避
            for _ in range(6):
                store.insert_dialogue(
                    sid,
                    role=DialogueRole.ASSISTANT,
                    content=f"无关系统播报内容编号_{flush_seq}",
                    track=TrackType.BACKGROUND,
                )
                flush_seq += 1
        clock.advance(hours=1)

    assert triggered_hours == [0, 24, 72, 168, 336]
    final_rec = store.get_record(fact.id)
    assert final_rec is not None and final_rec.bg_surface_count == 5