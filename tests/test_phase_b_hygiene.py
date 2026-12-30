"""v1.6.0 Phase B 专项测试：两级写入去重、30 分钟草稿白名单、向量 MMR 与 4 档离散重要度。"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Sequence

import pytest

from gnw_lite.attention import (
    MMR_VECTOR_SIM_LIMIT,
    AttentionEngine,
    EmbeddingScorer,
    ScoredCandidate,
    TextEmbedder,
)
from gnw_lite.engine import GNWEngine
from gnw_lite.llm import (
    HARD_CONSTRAINT,
    SEED_PERSONA_VIOLET,
    SYSTEM_PERSONA_V153,
    ScriptedMockAdapter,
    build_broadcast_prompt,
    parse_workspace_response,
)
from gnw_lite.models import (
    IMPORTANCE_TIER_MAP,
    MemoryProposal,
    Record,
    RecordKind,
    RecordStatus,
    VirtualClock,
    WorkspaceUpdateProposal,
)
from gnw_lite.store import GNWStore


class _MapEmbedder(TextEmbedder):
    """确定性可控向量桩：按文本关键词映射预置向量并统计批量调用次数。"""

    model_name = "stub-bge-m3"

    def __init__(self, mapping: dict[str, list[float]], default: list[float] | None = None) -> None:
        self.mapping = dict(mapping)
        self.default = default or [0.0, 0.0, 0.0, 1.0]
        self.batch_calls: int = 0
        self.embedded_batches: list[list[str]] = []

    def embed(self, texts: Sequence[str]) -> list[list[float]]:
        self.batch_calls += 1
        self.embedded_batches.append(list(texts))
        out: list[list[float]] = []
        for t in texts:
            vec = self.default
            for key, v in self.mapping.items():
                if key in t:
                    vec = v
                    break
            out.append(list(vec))
        return out


# ------------------------------------------------------------------
# 1. 第一级：写入期硬去重（fact >= 0.90 / task 15m 内 >= 0.82）
# ------------------------------------------------------------------


def test_write_dedupe_fact_skip_and_supersede_without_killing_parallel(tmp_path: Path) -> None:
    t0 = 1_800_000_000.0
    clock = VirtualClock(t0)
    store = GNWStore(tmp_path / "dedupe_fact.db", clock=clock)
    sid = "s_dedupe_fact"

    # 向量设定：
    # - 快捷方式旧/纯复述/扩充版：cos >= 0.95
    # - 平行独立事实（硬件联调）：cos = 0.0
    emb = _MapEmbedder(
        {
            "桌面快捷方式": [1.0, 0.0, 0.0, 0.0],
            "快捷入口": [0.99, 0.14, 0.0, 0.0],  # cos ≈ 0.990
            "多导仪": [0.0, 1.0, 0.0, 0.0],  # 正交平行事实
        }
    )
    scorer = EmbeddingScorer(embedder=emb, min_sim_floor=0.48, clock=clock)
    step = {"n": 0}

    def _handler(_ctx) -> str:
        step["n"] += 1
        if step["n"] == 1:
            p = WorkspaceUpdateProposal(
                memory_candidates=[
                    MemoryProposal(kind="fact", content="通过桌面快捷方式打开客户端", importance="normal")
                ]
            )
        elif step["n"] == 2:
            # 纯复述（长度差 < 4 字，cos ≈ 0.99 >= 0.90）-> 跳过写入
            p = WorkspaceUpdateProposal(
                memory_candidates=[
                    MemoryProposal(kind="fact", content="通过快捷入口打开客户端", importance="normal")
                ]
            )
        elif step["n"] == 3:
            # 明显更完整（长度多出 >= 4 字，cos >= 0.90）-> 自动 supersede 旧记并写入新记
            p = WorkspaceUpdateProposal(
                memory_candidates=[
                    MemoryProposal(
                        kind="fact",
                        content="通过桌面快捷方式打开客户端并固定在任务栏左侧启动",
                        importance="normal",
                    )
                ]
            )
        else:
            # 平行独立事实 -> 绝不误杀
            p = WorkspaceUpdateProposal(
                memory_candidates=[
                    MemoryProposal(kind="fact", content="多导仪已准备好做基线采集", importance="normal")
                ]
            )
        return f"<workspace_update>\n{p.model_dump_json()}\n</workspace_update>\n好的。"

    engine = GNWEngine(
        store,
        ScriptedMockAdapter(handler=_handler),
        attention=AttentionEngine(scorer=scorer),
        enable_recent_drafts=False,
    )

    # Turn 1：写入首条并当场缓存 embedding
    engine.handle_user_input(sid, "先记一下")
    active = store.list_active_memories(sid, kind=RecordKind.FACT)
    assert len(active) == 1
    first_id = active[0].id
    assert isinstance(active[0].meta.get("embedding"), list) and len(active[0].meta["embedding"]) == 4

    # Turn 2（1 分钟后）：纯复述 -> 跳过
    clock.advance(minutes=1)
    engine.handle_user_input(sid, "再提一句")
    active2 = store.list_active_memories(sid, kind=RecordKind.FACT)
    assert [r.id for r in active2] == [first_id]

    # Turn 3（2 分钟后）：更完整 -> 自动 supersede 旧记
    clock.advance(minutes=1)
    engine.handle_user_input(sid, "补充细节")
    active3 = store.list_active_memories(sid, kind=RecordKind.FACT)
    assert len(active3) == 1
    assert active3[0].id != first_id
    assert "任务栏左侧" in active3[0].content
    old = store.get_record(first_id)
    assert old is not None and old.status == RecordStatus.SUPERSEDED

    # Turn 4：平行事实保留并存
    clock.advance(minutes=1)
    engine.handle_user_input(sid, "另外说下设备")
    active4 = store.list_active_memories(sid, kind=RecordKind.FACT)
    assert len(active4) == 2


def test_write_dedupe_task_short_window_and_parallel_task_safety(tmp_path: Path) -> None:
    t0 = 1_800_000_000.0
    clock = VirtualClock(t0)
    store = GNWStore(tmp_path / "dedupe_task.db", clock=clock)
    sid = "s_dedupe_task"

    # 模拟实测簇 E（cos ≈ 0.85 >= 0.82，1 分钟内重复建单）vs 不同时间/不同科目平行考试
    emb = _MapEmbedder(
        {
            "控制电机考试A": [1.0, 0.0, 0.0],
            "控制电机考试B": [0.85, 0.5268, 0.0],  # cos = 0.85 >= 0.82
            "控制电机复试": [0.85, 0.5268, 0.0],  # 高余弦但截止差 24h -> 不误杀
            "信号系统考试": [0.20, 0.9798, 0.0],  # 低余弦平行科目 -> 不误杀
        }
    )
    scorer = EmbeddingScorer(embedder=emb, min_sim_floor=0.48, clock=clock)
    step = {"n": 0}

    def _handler(_ctx) -> str:
        step["n"] += 1
        if step["n"] == 1:
            cand = MemoryProposal(kind="task", content="控制电机考试A 复习标红题", importance="critical", due_in_minutes=660)
        elif step["n"] == 2:
            # 1 分钟后再次建单，due 仅差 1 分钟 -> 合并覆盖
            cand = MemoryProposal(kind="task", content="控制电机考试B 考前把标红题再过一遍", importance="critical", due_in_minutes=660)
        elif step["n"] == 3:
            # 虽高余弦但截止时间相差 24 小时 -> 平行任务不误杀
            cand = MemoryProposal(kind="task", content="控制电机复试 准备口试", importance="critical", due_in_minutes=2100)
        else:
            # 同时间段不同科目（低余弦） -> 平行任务不误杀
            cand = MemoryProposal(kind="task", content="信号系统考试 过一遍傅里叶变换", importance="critical", due_in_minutes=650)
        p = WorkspaceUpdateProposal(memory_candidates=[cand])
        return f"<workspace_update>\n{p.model_dump_json()}\n</workspace_update>\n记下了。"

    engine = GNWEngine(
        store,
        ScriptedMockAdapter(handler=_handler),
        attention=AttentionEngine(scorer=scorer),
        enable_recent_drafts=False,
    )

    engine.handle_user_input(sid, "建第一个")
    t1_id = store.list_active_memories(sid, kind=RecordKind.TASK)[0].id

    clock.advance(minutes=1)
    engine.handle_user_input(sid, "建重复的")
    tasks_after_2 = store.list_active_memories(sid, kind=RecordKind.TASK)
    assert len(tasks_after_2) == 1
    assert tasks_after_2[0].id != t1_id
    assert store.get_record(t1_id).status == RecordStatus.SUPERSEDED  # type: ignore[union-attr]

    clock.advance(minutes=1)
    engine.handle_user_input(sid, "建不同时间的")
    assert len(store.list_active_memories(sid, kind=RecordKind.TASK)) == 2

    clock.advance(minutes=1)
    engine.handle_user_input(sid, "建不同科目的")
    assert len(store.list_active_memories(sid, kind=RecordKind.TASK)) == 3


def test_phase_b_feature_flags_off_disables_write_dedupe_and_drafts(tmp_path: Path) -> None:
    t0 = 1_800_000_000.0
    clock = VirtualClock(t0)
    store = GNWStore(tmp_path / "flags_off.db", clock=clock)
    sid = "s_flags_off"

    emb = _MapEmbedder({"快捷方式": [1.0, 0.0]})
    scorer = EmbeddingScorer(embedder=emb, min_sim_floor=0.48, clock=clock)

    def _handler(_ctx) -> str:
        p = WorkspaceUpdateProposal(
            memory_candidates=[MemoryProposal(kind="fact", content="通过快捷方式进入", importance=0.6)]
        )
        return f"<workspace_update>\n{p.model_dump_json()}\n</workspace_update>\n收到。"

    adapter = ScriptedMockAdapter(handler=_handler)
    engine = GNWEngine(
        store,
        adapter,
        attention=AttentionEngine(scorer=scorer),
        enable_write_dedupe=False,
        enable_recent_drafts=False,
        enable_vector_mmr=False,
        enable_discrete_importance=False,
    )
    engine.handle_user_input(sid, "你好")
    clock.advance(minutes=1)
    engine.handle_user_input(sid, "再聊一句")

    # 关开关后：不去重（两条并存）、无草稿段、Prompt 回退旧浮点说明
    assert len(store.list_active_memories(sid, kind=RecordKind.FACT)) == 2
    ctx = adapter.call_history[-1]
    assert ctx.recent_drafts == []
    assert ctx.use_discrete_importance is False
    _, usr_p = build_broadcast_prompt(ctx)
    assert "近期30分钟短期草稿台账" not in usr_p
    assert "0.0~1.0 的小数" in usr_p


# ------------------------------------------------------------------
# 2. 第二级：30 分钟草稿白名单（上限 3 条、独立隔离段、允许不在槽内作废）
# ------------------------------------------------------------------


def test_recent_drafts_whitelist_cap3_isolation_and_progressive_invalidation(tmp_path: Path) -> None:
    t0 = 1_800_000_000.0
    clock = VirtualClock(t0)
    store = GNWStore(tmp_path / "drafts.db", clock=clock)
    sid = "s_drafts"

    # 插入 1 条 45 分钟前的旧记录（超出 30m）+ 4 条近 10 分钟内的草稿
    old_rec = store.insert_record(
        Record(
            session_id=sid,
            kind=RecordKind.FACT,
            content="四十五分钟前记下的老草稿",
            importance=0.70,
            last_accessed_at=t0 - 45 * 60,
            created_at=t0 - 45 * 60,
        )
    )
    recent_ids: list[str] = []
    for i in range(4):
        r = store.insert_record(
            Record(
                session_id=sid,
                kind=RecordKind.FACT,
                content=f"近十分钟硬件联调进度第{i + 1}条",
                importance=0.70,
                last_accessed_at=t0 - (10 - i) * 60,
                created_at=t0 - (10 - i) * 60,
            )
        )
        recent_ids.append(r.id)

    # 模拟模型把最新那条不在 Top-3 槽位的草稿放进 invalidate_ids（同时写入更完整新进展）
    target_draft_id = recent_ids[-1]

    def _handler(ctx) -> str:
        # 校验：最多 3 条、按最新排序、不含 45 分钟前旧记
        assert len(ctx.recent_drafts) == 3
        draft_id_set = {d.id for d in ctx.recent_drafts}
        assert old_rec.id not in draft_id_set
        assert target_draft_id in draft_id_set
        # 同时验证 Prompt 隔离段与防泄密指令
        _, usr_p = build_broadcast_prompt(ctx)
        assert "=== 近期30分钟短期草稿台账（最多3条，不占工作台槽位）===" in usr_p
        assert "严禁在无关闲聊中主动提及" in usr_p

        p = WorkspaceUpdateProposal(
            invalidate_ids=[target_draft_id, old_rec.id],  # old_rec 不在白名单应被内核拒掉
            memory_candidates=[
                MemoryProposal(
                    kind="fact",
                    content="硬件联调定位为无线远程渲染过热降频导致掉线",
                    importance="normal",
                )
            ],
        )
        return f"<workspace_update>\n{p.model_dump_json()}\n</workspace_update>\n记好了，旧进度已划去。"

    # 使用词面 scorer 且发一句完全不命中槽位的简短补充，确保 target_draft_id 不在 Top-3 槽位中
    engine = GNWEngine(store, ScriptedMockAdapter(handler=_handler))
    res = engine.handle_user_input(sid, "刚测出来是过热降频")
    assert res.slots == []  # 确实不在 Top-3 槽位中

    # target_draft_id 因在 30 分钟草稿白名单中而被成功作废；old_rec 超出 30m 被白名单拦截仍为 active
    assert store.get_record(target_draft_id).status == RecordStatus.SUPERSEDED  # type: ignore[union-attr]
    assert store.get_record(old_rec.id).status == RecordStatus.ACTIVE  # type: ignore[union-attr]


# ------------------------------------------------------------------
# 3. 向量余弦 MMR（拦下近重复语义簇 + 保留改口豁免 + 无向量回退）
# ------------------------------------------------------------------


def test_vector_mmr_blocks_semantic_duplicate_and_preserves_negation_exemption() -> None:
    t0 = 1_800_000_000.0
    attn = AttentionEngine()

    r1 = Record(
        id="rec_1",
        session_id="s",
        kind=RecordKind.FACT,
        content="HoloLens 2 无线串流空场景运行中会突然掉线",
        importance=0.80,
        last_accessed_at=t0,
        created_at=t0,
        meta={"embedding": [1.0, 0.0, 0.0]},
    )
    # 词面 Bigram 极低（<0.30），但向量余弦 = 0.85 >= 0.80 -> 应被向量 MMR 跳过
    r2_sem_dup = Record(
        id="rec_2",
        session_id="s",
        kind=RecordKind.FACT,
        content="头显通过 Wi-Fi 远程渲染发热导致连接断开",
        importance=0.78,
        last_accessed_at=t0,
        created_at=t0 + 1,
        meta={"embedding": [0.85, 0.5268, 0.0]},
    )
    # 含改口/否定词（“不再”）且 cos = 0.90 >= 0.80 -> 必须触发改口豁免保留！
    r3_neg = Record(
        id="rec_3",
        session_id="s",
        kind=RecordKind.FACT,
        content="不再使用无线串流，改为有线连接调试",
        importance=0.76,
        last_accessed_at=t0,
        created_at=t0 + 2,
        meta={"embedding": [0.90, 0.4359, 0.0]},
    )
    # 不同主题（正交向量）-> 应补入槽位
    r4_other = Record(
        id="rec_4",
        session_id="s",
        kind=RecordKind.FACT,
        content="多导仪采集端先用一次性心电电极取基线",
        importance=0.72,
        last_accessed_at=t0,
        created_at=t0 + 3,
        meta={"embedding": [0.0, 0.0, 1.0]},
    )

    cands = [
        ScoredCandidate(record=r1, relevance=0.90, decay_or_novelty=1.0, urgency=0.2, score=0.85),
        ScoredCandidate(record=r2_sem_dup, relevance=0.88, decay_or_novelty=1.0, urgency=0.2, score=0.83),
        ScoredCandidate(record=r3_neg, relevance=0.85, decay_or_novelty=1.0, urgency=0.2, score=0.80),
        ScoredCandidate(record=r4_other, relevance=0.75, decay_or_novelty=1.0, urgency=0.2, score=0.70),
    ]

    slots_vec = attn.select_user_slots_mmr(cands, max_slots=3, use_vector_mmr=True, vector_sim_limit=MMR_VECTOR_SIM_LIMIT)
    ids_vec = [s.record_id for s in slots_vec]
    assert ids_vec == ["rec_1", "rec_3", "rec_4"]  # rec_2 被拦，rec_3 豁免保留，rec_4 顺位补槽

    # 关开关回退 Bigram（rec_2 与 rec_1 词面 Bigram 极低，回退后 rec_2 会挤进 Top-3）
    slots_bigram = attn.select_user_slots_mmr(cands, max_slots=3, use_vector_mmr=False)
    ids_bigram = [s.record_id for s in slots_bigram]
    assert "rec_2" in ids_bigram


# ------------------------------------------------------------------
# 4. 4 档离散重要度映射 + 旧浮点兼容 + 0.50 门禁联动 + 人设不变量
# ------------------------------------------------------------------


@pytest.mark.parametrize(
    ("raw_val", "expected"),
    [
        ("noise", 0.25),
        ("EPHEMERAL", 0.45),
        (" normal ", 0.70),
        ("critical", 0.90),
        (0.65, 0.65),
        ("0.72", 0.72),
    ],
)
def test_discrete_importance_mapping_and_float_backcompat(raw_val, expected: float) -> None:
    mp = MemoryProposal(kind="fact", content="测试内容", importance=raw_val)
    assert mp.importance == pytest.approx(expected, abs=1e-9)
    assert IMPORTANCE_TIER_MAP == {"noise": 0.25, "ephemeral": 0.45, "normal": 0.70, "critical": 0.90}


def test_discrete_importance_invalid_string_rejected_and_gate_blocks_noise_ephemeral(tmp_path: Path) -> None:
    with pytest.raises(Exception):
        MemoryProposal(kind="fact", content="非法档位", importance="super_high")

    raw_xml = (
        "<workspace_update>\n"
        + json.dumps(
            {
                "goal": None,
                "next_focus": [],
                "invalidate_ids": [],
                "complete_task_ids": [],
                "memory_candidates": [
                    {"kind": "fact", "content": "通过桌面快捷方式进入", "keywords": [], "importance": "noise"},
                    {"kind": "fact", "content": "今天路上堵车半小时", "keywords": [], "importance": "ephemeral"},
                    {"kind": "fact", "content": "头疼吃了感冒药有缓解", "keywords": [], "importance": "normal"},
                    {"kind": "fact", "content": "青霉素过敏严禁使用", "keywords": [], "importance": "critical"},
                ],
            },
            ensure_ascii=False,
        )
        + "\n</workspace_update>\n记好了。"
    )
    prop, _ = parse_workspace_response(raw_xml)
    assert [c.importance for c in prop.memory_candidates] == [0.25, 0.45, 0.70, 0.90]

    clock = VirtualClock(1_800_000_000.0)
    store = GNWStore(tmp_path / "tier_gate.db", clock=clock)
    engine = GNWEngine(store, ScriptedMockAdapter(handler=lambda _ctx: raw_xml))
    engine.handle_user_input("s_tier", "记一下今天的情况")

    active_contents = {r.content for r in store.list_active_memories("s_tier", kind=RecordKind.FACT)}
    assert active_contents == {"头疼吃了感冒药有缓解", "青霉素过敏严禁使用"}

    # 严格不变量核验：Phase B 绝不改动 SEED_PERSONA_VIOLET 与 HARD_CONSTRAINT
    assert SYSTEM_PERSONA_V153 == SEED_PERSONA_VIOLET + HARD_CONSTRAINT
    assert len(HARD_CONSTRAINT) == 87
