from __future__ import annotations

import math
from pathlib import Path
from typing import Sequence

import pytest

from gnw_lite.attention import (
    BigramLexicalScorer,
    EmbeddingBudgetExceeded,
    EmbeddingScorer,
    OpenAICompatEmbedder,
    TextEmbedder,
    cosine_similarity,
    resolve_scorer,
)
from gnw_lite.models import Record, RecordKind, VirtualClock
from gnw_lite.store import GNWStore


class FakeEmbedder(TextEmbedder):
    """确定性哈希袋向量桩：同文本必得同向量，用于零成本的算例复算。"""

    model_name = "fake-hash-v1"

    def __init__(self, dim: int = 16) -> None:
        self.dim = dim
        self.batch_calls = 0
        self.texts_sent: list[str] = []
        self.inject_bad: float | None = None

    def vector(self, text: str) -> list[float]:
        vec = [0.0] * self.dim
        for ch in text:
            vec[ord(ch) % self.dim] += 1.0
        norm = math.sqrt(sum(x * x for x in vec)) or 1.0
        vec = [x / norm for x in vec]
        if self.inject_bad is not None:
            vec[0] = self.inject_bad
        return vec

    def embed(self, texts: Sequence[str]) -> list[list[float]]:
        self.batch_calls += 1
        self.texts_sent.extend(texts)
        return [self.vector(text) for text in texts]


@pytest.fixture
def clock() -> VirtualClock:
    return VirtualClock(initial_epoch=1_767_225_600.0)


@pytest.fixture
def store(tmp_path: Path, clock: VirtualClock) -> GNWStore:
    return GNWStore(tmp_path / "embed.db", clock=clock)


def _seed(store: GNWStore, clock: VirtualClock, sid: str, text: str) -> Record:
    return store.insert_record(
        Record(
            session_id=sid,
            kind=RecordKind.FACT,
            content=text,
            importance=0.85,
            last_accessed_at=clock.now(),
            created_at=clock.now(),
        )
    )


def test_new_memory_embedded_once_and_persisted(
    store: GNWStore, clock: VirtualClock
) -> None:
    """算例 1：新记忆首次检索时计算向量并落盘，之后终身复用，不再回源。

    前置断言：桩向量对同一文本是确定性的，cos=1.0，故命中 floor 是必然而非偶然。
    """
    sid = "s_emb_1"
    rec = _seed(store, clock, sid, "用户平时喜欢吃川味火锅")

    fake = FakeEmbedder()
    scorer = EmbeddingScorer(fake, min_sim_floor=0.45, max_daily_calls=100, clock=clock)

    first = scorer.retrieve_and_score_relevance(store, sid, "川味火锅", limit=30)
    assert [r.id for r, _ in first] == [rec.id]
    # 算例必复算：期望值由桩向量独立算出，禁止"写个 1.0 就当它是"
    expected = cosine_similarity(fake.vector("川味火锅"), fake.vector(rec.content))
    assert expected >= 0.45
    assert math.isclose(first[0][1], round(expected, 6), abs_tol=1e-9)
    assert fake.texts_sent.count(rec.content) == 1

    persisted = store.get_record(rec.id)
    assert persisted is not None
    assert len(persisted.meta["embedding"]) == fake.dim
    assert persisted.meta["embed_model"] == fake.model_name

    # 换查询再次检索：记录向量必须从落盘复用，正文只应被送出过 1 次
    scorer.retrieve_and_score_relevance(store, sid, "用户平时喜欢吃川味", limit=30)
    assert fake.texts_sent.count(rec.content) == 1


def test_same_query_second_retrieval_makes_zero_network_calls(
    store: GNWStore, clock: VirtualClock
) -> None:
    """算例 2：相同 query 命中 LRU 后网络调用数不再增长（后台每 tick 巡检的核心成本控制）。"""
    sid = "s_emb_2"
    _seed(store, clock, sid, "电赛飞控姿态解算卡尔曼滤波调参记录")

    fake = FakeEmbedder()
    scorer = EmbeddingScorer(fake, min_sim_floor=0.0, max_daily_calls=100, clock=clock)

    scorer.retrieve_and_score_relevance(store, sid, "飞控姿态解算", limit=30)
    calls_after_first = fake.batch_calls
    texts_after_first = len(fake.texts_sent)
    assert calls_after_first >= 1

    for _ in range(5):
        scorer.retrieve_and_score_relevance(store, sid, "飞控姿态解算", limit=30)

    assert fake.batch_calls == calls_after_first
    assert len(fake.texts_sent) == texts_after_first


def test_daily_budget_circuit_breaker(store: GNWStore, clock: VirtualClock) -> None:
    """算例 3：超过每日上限必须熔断抛异常，而不是静默降级或无限重试。"""
    sid = "s_emb_3"
    for i in range(3):
        _seed(store, clock, sid, f"记忆条目编号{i}用于触发批量向量化")

    fake = FakeEmbedder()
    # 3 条记忆 + 1 条查询 = 4 次调用需求，上限设 2 必被拦下
    scorer = EmbeddingScorer(fake, min_sim_floor=0.0, max_daily_calls=2, clock=clock)

    with pytest.raises(EmbeddingBudgetExceeded):
        scorer.retrieve_and_score_relevance(store, sid, "记忆条目", limit=30)

    assert scorer.budget_events == 1
    assert scorer.network_calls == 0  # 先记账后调用：被拦下时不得产生任何真实调用


def test_nonfinite_embedding_rejected_at_boundary(
    store: GNWStore, clock: VirtualClock
) -> None:
    """算例 4：NaN / Inf 向量必须在落盘边界被拦截。

    NaN 会击穿余弦比较（任何比较恒 False）等价于静默漏召回，且 json.dumps 会写出非法 JSON。
    """
    sid = "s_emb_4"
    rec = _seed(store, clock, sid, "边界校验用记忆")

    for bad in (float("nan"), float("inf"), float("-inf")):
        with pytest.raises(ValueError):
            store.cache_record_embedding(sid, rec.id, [0.1, bad, 0.3], "fake-hash-v1")

    # 校验失败不得污染既有 meta
    assert "embedding" not in (store.get_record(rec.id).meta or {})

    # 嵌入器侧返回坏向量时同样透传失败，不允许静默写盘
    fake = FakeEmbedder()
    fake.inject_bad = float("nan")
    scorer = EmbeddingScorer(fake, min_sim_floor=0.0, max_daily_calls=100, clock=clock)
    with pytest.raises(ValueError):
        scorer.retrieve_and_score_relevance(store, sid, "边界", limit=30)


def test_scorer_factory_never_silently_degrades_on_explicit_embedding(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """算例 5：显式 --scorer embedding 缺凭证必须硬失败；auto 才允许降级且必须给出横幅。

    注：本用例断言的是「缺凭证」这一状态，而 OpenAICompatEmbedder 的构造是
    `api_key or os.getenv("GNW_EMBED_API_KEY")`，传空串会回退到环境变量。
    因此必须显式清掉环境变量，否则在已配置 key 的机器上 `configured` 为 True，
    用例会因环境而假失败（与代码行为无关）。
    """
    for _k in ("GNW_EMBED_API_KEY", "GNW_RERANK_API_KEY"):
        monkeypatch.delenv(_k, raising=False)

    unconfigured = OpenAICompatEmbedder(api_key="", base_url="https://example.invalid/v1")
    assert unconfigured.configured is False

    with pytest.raises(RuntimeError):
        resolve_scorer("embedding", embedder=unconfigured)

    scorer, effective, banner = resolve_scorer("auto", embedder=unconfigured)
    assert effective == "lexical"
    assert "不可作为 v1.5.2" in banner
    assert isinstance(scorer, BigramLexicalScorer)

    configured = OpenAICompatEmbedder(api_key="dummy", base_url="https://example.invalid/v1")
    scorer2, effective2, banner2 = resolve_scorer("auto", embedder=configured)
    assert effective2 == "embedding"
    assert banner2 == ""
    assert isinstance(scorer2, EmbeddingScorer)


def test_cosine_similarity_degenerate_inputs_are_safe() -> None:
    """补充：维度不一致 / 零向量 / 空向量一律 0.0，不得抛异常打断整轮 tick。"""
    assert cosine_similarity([1.0, 0.0], [1.0]) == 0.0
    assert cosine_similarity([], [1.0, 2.0]) == 0.0
    assert cosine_similarity([0.0, 0.0], [1.0, 2.0]) == 0.0
    assert math.isclose(cosine_similarity([1.0, 0.0], [1.0, 0.0]), 1.0, abs_tol=1e-12)
