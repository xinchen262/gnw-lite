"""GNW-Lite v2.0 专项回归与能力验证测试。"""

from __future__ import annotations

import json
from pathlib import Path

from gnw_lite.attention import (
    AttentionEngine,
    EmbeddingScorer,
    TextEmbedder,
)
from gnw_lite.engine import GNWEngine
from gnw_lite.llm import (
    BroadcastContext,
    ScriptedMockAdapter,
    build_broadcast_prompt,
)
from gnw_lite.models import (
    Record,
    RecordKind,
    RecordStatus,
    TrackType,
    VirtualClock,
    WorkspaceUpdateProposal,
)
from gnw_lite.s2_adapter import GNWLiteS2Retriever
from gnw_lite.store import GNWStore


class _FixedEmbedder(TextEmbedder):
    model_name = "stub-fixed-4d"
    configured = True

    def __init__(self, mapping: dict[str, list[float]]) -> None:
        self.mapping = mapping
        self.calls = 0

    def embed(self, texts):
        self.calls += 1
        return [self.mapping.get(t, [1.0, 0.0, 0.0, 0.0]) for t in texts]


def test_v2_write_dedupe_negation_supersedes_instead_of_skipping(tmp_path: Path) -> None:
    """P0 修复验证：新旧事实余弦 >= 0.90 且字数差 < 4，但含否定/改口词时，必须 supersede 旧条而非静默跳过。"""
    clock = VirtualClock()
    store = GNWStore(tmp_path / "neg.db", clock=clock)
    old_text = "我打算买红轴机械键盘"
    new_text = "我不买红轴机械键盘了"  # 仅多 1 字（<4），余弦极高，但含否定词「不」
    emb = _FixedEmbedder(
        {
            old_text: [1.0, 0.0, 0.0, 0.0],
            new_text: [0.99, 0.14, 0.0, 0.0],  # cos ≈ 0.9901 >= 0.90
        }
    )
    scorer = EmbeddingScorer(emb, clock=clock)

    turn = {"n": 0}

    def _handler(ctx: BroadcastContext) -> str:
        turn["n"] += 1
        content = old_text if turn["n"] == 1 else new_text
        prop = WorkspaceUpdateProposal.model_validate(
            {"memory_candidates": [{"kind": "fact", "content": content, "importance": "normal"}]}
        )
        return f"<workspace_update>{prop.model_dump_json()}</workspace_update>好的。"

    engine = GNWEngine(store, ScriptedMockAdapter(handler=_handler), attention=AttentionEngine(scorer))
    engine.handle_user_input("s1", old_text)
    clock.advance(minutes=10)
    engine.handle_user_input("s1", new_text)

    actives = [r for r in store.list_active_memories("s1") if r.kind == RecordKind.FACT]
    assert len(actives) == 1
    assert actives[0].content == new_text


def test_v2_bg_budget_exhausted_skips_retrieval_calls(tmp_path: Path) -> None:
    """P0 修复验证：24h 后台预算耗尽时直接早退，0 次触发 evaluate_background_candidates。"""
    clock = VirtualClock()
    store = GNWStore(tmp_path / "bg.db", clock=clock)
    called = {"n": 0}

    class _SpyAttention(AttentionEngine):
        def evaluate_background_candidates(self, *args, **kwargs):
            called["n"] += 1
            return super().evaluate_background_candidates(*args, **kwargs)

    engine = GNWEngine(
        store,
        ScriptedMockAdapter(),
        attention=_SpyAttention(),
        bg_daily_budget=0,
    )
    res = engine.tick("s1")
    assert not res.ignited
    assert res.reason == "bg_daily_budget_exhausted"
    assert called["n"] == 0


def test_v2_prompt_prefix_cache_order_and_active_task_index(tmp_path: Path) -> None:
    """v2.0 验证：静态输出规范置顶（Prefix Cache 友好）且槽位外活跃待办注入速查索引。"""
    clock = VirtualClock()
    store = GNWStore(tmp_path / "idx.db", clock=clock)
    task = store.insert_record(
        Record(
            session_id="s1",
            kind=RecordKind.TASK,
            status=RecordStatus.ACTIVE,
            content="提交电子设计竞赛结题报告",
            importance=0.9,
            due_at=clock.now() + 3600.0,
            last_accessed_at=clock.now(),
            created_at=clock.now(),
        )
    )
    adapter = ScriptedMockAdapter()
    engine = GNWEngine(store, adapter)
    engine.handle_user_input("s1", "今天天气不错")

    assert len(adapter.call_history) == 1
    ctx = adapter.call_history[0]
    assert any(t.id == task.id for t in ctx.active_tasks_index)
    _, usr_p = build_broadcast_prompt(ctx)
    assert usr_p.index("=== 输出规范 ===") < usr_p.index("=== 触发状态 ===")
    assert "=== 活跃待办速查索引" in usr_p
    assert task.id in usr_p


def test_v2_opt_d_hybrid_boosts_lexical_match(tmp_path: Path) -> None:
    """v2.0 验证：opt_d_hybrid 在同等向量分下优先抬升词面精确命中记忆。"""
    clock = VirtualClock()
    store = GNWStore(tmp_path / "hyb.db", clock=clock)
    r_exact = store.insert_record(
        Record(
            session_id="s1",
            kind=RecordKind.FACT,
            content="单据E856对应秋汀巡检日期为13日",
            importance=0.7,
            last_accessed_at=clock.now(),
            created_at=clock.now(),
        )
    )
    r_other = store.insert_record(
        Record(
            session_id="s1",
            kind=RecordKind.FACT,
            content="某地巡检流程一般安排在月中旬",
            importance=0.7,
            last_accessed_at=clock.now(),
            created_at=clock.now(),
        )
    )
    emb = _FixedEmbedder(
        {
            r_exact.content: [0.8, 0.6, 0.0, 0.0],
            r_other.content: [0.8, 0.6, 0.0, 0.0],
            "单据E856的巡检日期": [0.8, 0.6, 0.0, 0.0],
        }
    )
    scorer = EmbeddingScorer(emb, clock=clock)
    scorer.user_ranking_mode = "opt_d_hybrid"
    attn = AttentionEngine(scorer)
    scored = attn.score_user_candidates(store, "s1", "单据E856的巡检日期", clock.now())
    assert len(scored) == 2
    assert scored[0].record.id == r_exact.id
    assert scored[0].score > scored[1].score


def test_v2_s2_adapter_4d2b_contract() -> None:
    """v2.0 验证：S2 离线检索适配器满足 4D+2B 契约、严格限容且零重复。"""
    docs = [
        {"id": f"d{i}", "text": f"样本记录编号X{i}在三号仓库", "vector": [1.0 if i == 0 else 0.1, 0.5, 0.2, 0.1]}
        for i in range(10)
    ]
    docs[7]["text"] = "特殊编号K999精确匹配测试段落"
    queries = [{"id": "q1", "query": "特殊编号K999精确匹配", "vector": [1.0, 0.5, 0.2, 0.1], "topK": 6}]

    retriever = GNWLiteS2Retriever(mode="4d2b")
    out = retriever.evaluate_room(docs, queries, top_k=6)
    assert out["mode"] == "4d2b"
    hits = out["results"][0]["hits"]
    hit_ids = [h["id"] for h in hits]
    assert len(hit_ids) == 6
    assert len(set(hit_ids)) == 6
    assert "d0" in hit_ids  # Dense top-1
    assert "d7" in hit_ids  # Bigram 专槽命中精确编号
