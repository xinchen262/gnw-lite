"""v1.5.3 封板单测：车道三 AND 门禁 / 精排双阶段 / 写入门禁与 due_in_minutes。

全部离线：向量与精排都用注入的假实现或 monkeypatch，不触网、不依赖任何密钥。
"""

from __future__ import annotations

import math
from pathlib import Path

import httpx
import pytest

from gnw_lite import attention as attention_mod
from gnw_lite.attention import (
    BG_BASE_FLOOR,
    BG_SIM_FLOOR,
    LANE1_GAMMA,
    LANE1_W_I,
    USER_SIM_FLOOR,
    AttentionEngine,
    BigramLexicalScorer,
    EmbeddingScorer,
    RelevanceScorer,
    RerankEmbeddingScorer,
    RerankUnavailable,
    TextEmbedder,
    resolve_scorer,
)
from gnw_lite.engine import FACT_MIN_IMPORTANCE, GNWEngine
from gnw_lite.llm import ScriptedMockAdapter
from gnw_lite.models import (
    MemoryProposal,
    Record,
    RecordKind,
    VirtualClock,
    WorkspaceUpdateProposal,
)
from gnw_lite.store import GNWStore

T0 = 1_767_225_600.0


@pytest.fixture
def clock() -> VirtualClock:
    return VirtualClock(initial_epoch=T0)


@pytest.fixture
def store(tmp_path: Path, clock: VirtualClock) -> GNWStore:
    return GNWStore(tmp_path / "v153.db", clock=clock)


# ----------------------------------------------------------------------
# 测试替身
# ----------------------------------------------------------------------
class _TopicEmbedder(TextEmbedder):
    """按话题切三正交轴，余弦只有 1.0 / 0.0 两档，便于断言门禁边界。"""

    model_name = "fake-topic-embedder"
    configured = True

    FLIGHT = ("飞控", "姿态", "卡尔曼", "四旋翼")
    MEDICAL = ("青霉素", "过敏")

    def embed(self, texts):
        out = []
        for text in texts:
            if any(k in text for k in self.FLIGHT):
                out.append([1.0, 0.0, 0.0])
            elif any(k in text for k in self.MEDICAL):
                out.append([0.0, 1.0, 0.0])
            else:
                out.append([0.0, 0.0, 1.0])
        return out


class _FixedBgScorer(RelevanceScorer):
    """车道三专用假 scorer：直接给定 (record, rel)，跳过检索，只验门禁形态。"""

    background_gate_mode = "and"
    use_pure_semantic_user_ranking = True

    def __init__(self, pairs):
        self._pairs = list(pairs)

    def retrieve_and_score_relevance(self, store, session_id, query, *, limit=30):
        return list(self._pairs)

    def score_background(self, store, session_id, query):
        return list(self._pairs)


class _FixedUserScorer(RelevanceScorer):
    """车道一专用假 scorer：直接给定 (record, rel)，用于精确控制余弦与排序形态。"""

    def __init__(self, pairs, *, mode: str = "opt_d", gamma: float = LANE1_GAMMA, w_i: float = LANE1_W_I):
        self._pairs = list(pairs)
        self.user_ranking_mode = mode
        self.lane1_gamma = gamma
        self.lane1_w_i = w_i

    def retrieve_and_score_relevance(self, store, session_id, query, *, limit=30):
        return list(self._pairs)


class _CosEmbedder(TextEmbedder):
    """可控余弦替身：把文本映射到预置的 2 维单位向量，query 固定为 [1, 0]。"""

    model_name = "fake-cos-embedder"

    def __init__(self, table: dict[str, list[float]]):
        self.table = dict(table)

    def embed(self, texts):
        return [self.table[t] for t in texts]


def _insert_fact(store: GNWStore, session_id: str, rid_content: str, *, importance: float, now: float, kind=RecordKind.FACT) -> Record:
    return store.insert_record(
        Record(
            session_id=session_id,
            kind=kind,
            content=rid_content,
            importance=importance,
            last_accessed_at=now,
            created_at=now,
        )
    )


def _expected_base(importance: float, *, novelty: float = 1.0, urgency: float = 0.20) -> float:
    return 0.35 * novelty + 0.45 * importance + 0.20 * urgency


# ----------------------------------------------------------------------
# 1. 车道三：独立 AND 门禁
# ----------------------------------------------------------------------
def test_bg_and_gate_fires_at_exact_floor_where_product_gate_would_fail(
    store: GNWStore, clock: VirtualClock
) -> None:
    """rel 恰等于 0.046 且 base >= 0.65 必须点火。

    这条同时是**形态已切换**的判据：同一组数据在 v1.5.2 乘积门禁下
    score = sqrt(0.046) * 0.795 ≈ 0.17 << 0.65，必然不点火。
    """
    sid = "s_and_floor"
    now = clock.now()
    rec = _insert_fact(store, sid, "飞控姿态解算的卡尔曼滤波过程噪声协方差矩阵还没做温漂标定", importance=0.9, now=now)
    engine = AttentionEngine(_FixedBgScorer([(rec, BG_SIM_FLOOR)]))

    fired = engine.evaluate_background_candidates(store, sid, "推进电赛四旋翼飞控姿态解算调试", "标定温漂", now)

    assert len(fired) == 1
    base = _expected_base(0.9)
    assert base >= BG_BASE_FLOOR
    # 乘积门禁的对照：同一个 rel/base 在 v1.5.2 公式下远达不到 0.65
    assert math.sqrt(BG_SIM_FLOOR) * base < BG_BASE_FLOOR
    # 队列排序分记 rel*base，不参与门禁
    assert fired[0].score == round(BG_SIM_FLOOR * base, 6)


def test_bg_and_gate_rejects_just_below_sim_floor(store: GNWStore, clock: VirtualClock) -> None:
    """rel = 0.045（差 0.001）必须不点火——硬门禁是 `>=`，不吃近似。"""
    sid = "s_and_below"
    now = clock.now()
    rec = _insert_fact(store, sid, "飞控姿态解算的卡尔曼滤波过程噪声协方差矩阵还没做温漂标定", importance=0.9, now=now)
    engine = AttentionEngine(_FixedBgScorer([(rec, BG_SIM_FLOOR - 0.001)]))

    assert engine.evaluate_background_candidates(store, sid, "推进电赛四旋翼飞控姿态解算调试", "标定温漂", now) == []


def test_bg_and_gate_rejects_high_rel_when_base_below_floor(store: GNWStore, clock: VirtualClock) -> None:
    """rel = 0.90 也不能替 base 兜底：base 是独立硬条件，这是 AND 的核心。

    importance=0.50 → base = 0.35 + 0.225 + 0.04 = 0.615 < 0.65。
    若仍是乘积形态，0.9 的高 rel 会把总分抬起来，掩盖 base 不足。
    """
    sid = "s_and_base"
    now = clock.now()
    rec = _insert_fact(store, sid, "飞控姿态解算的卡尔曼滤波过程噪声协方差矩阵还没做温漂标定", importance=0.50, now=now)
    engine = AttentionEngine(_FixedBgScorer([(rec, 0.90)]))

    base = _expected_base(0.50)
    assert base < BG_BASE_FLOOR
    assert engine.evaluate_background_candidates(store, sid, "推进电赛四旋翼飞控姿态解算调试", "标定温漂", now) == []


def test_bg_and_gate_skips_non_fact_even_with_perfect_score(store: GNWStore, clock: VirtualClock) -> None:
    """幽灵 TP 防线：task 记录即使 rel/base 都拉满也不进后台队列（内核只认 fact）。"""
    sid = "s_and_task"
    now = clock.now()
    rec = _insert_fact(
        store, sid, "飞控姿态解算的卡尔曼滤波过程噪声协方差矩阵还没做温漂标定",
        importance=1.0, now=now, kind=RecordKind.TASK,
    )
    engine = AttentionEngine(_FixedBgScorer([(rec, 1.0)]))

    assert engine.evaluate_background_candidates(store, sid, "推进电赛四旋翼飞控姿态解算调试", "标定温漂", now) == []


class _ProductBgScorer(RelevanceScorer):
    """词面轨门禁形态的假 scorer（background_gate_mode 默认 "product"），只验乘积门禁没被改。"""

    def __init__(self, pairs):
        self._pairs = list(pairs)

    def retrieve_and_score_relevance(self, store, session_id, query, *, limit=30):
        return list(self._pairs)


def test_bigram_lexical_scorer_keeps_mode_bits(store: GNWStore, clock: VirtualClock) -> None:
    """词面轨零回归：两个模式位必须保持 False / "product"。"""
    scorer = BigramLexicalScorer()
    assert scorer.background_gate_mode == "product"
    assert scorer.use_pure_semantic_user_ranking is False


def test_product_gate_still_divides_rel_before_gate(store: GNWStore, clock: VirtualClock) -> None:
    """词面轨仍是 0.65 乘积门禁：score = rel**0.5 * base，且门禁卡在乘积上。

    - rel=0.046 在 AND 门下会点火，在乘积门下必然不点火（sqrt 后才 0.21）→ 形态未串味；
    - rel=0.90 时 score 必须是 sqrt(0.9)*base 而非 0.9*base。
    """
    sid = "s_lex_product"
    now = clock.now()
    low = _insert_fact(store, sid, "飞控姿态解算的卡尔曼滤波过程噪声协方差矩阵还没做温漂标定", importance=0.9, now=now)
    high = _insert_fact(store, sid, "IMU 零偏温漂补偿系数还没复核", importance=0.9, now=now)

    base = _expected_base(0.9)
    assert math.sqrt(BG_SIM_FLOOR) * base < BG_BASE_FLOOR

    low_engine = AttentionEngine(_ProductBgScorer([(low, BG_SIM_FLOOR)]))
    assert low_engine.evaluate_background_candidates(store, sid, "飞控姿态解算温漂", "标定温漂", now) == []

    high_engine = AttentionEngine(_ProductBgScorer([(high, 0.90)]))
    fired = high_engine.evaluate_background_candidates(store, sid, "飞控姿态解算温漂", "标定温漂", now)
    assert len(fired) == 1
    assert fired[0].score == pytest.approx(round(math.sqrt(0.90) * base, 6), abs=1e-6)
    assert fired[0].score != pytest.approx(round(0.90 * base, 6), abs=1e-6)


def test_bigram_lexical_scorer_end_to_end_still_fires(store: GNWStore, clock: VirtualClock) -> None:
    """真实词面链路（FTS5 粗筛 + Bigram 覆盖率）仍能点火，行为与 v1.5.2 一致。"""
    sid = "s_lex_e2e"
    now = clock.now()
    content = "周五提交电赛飞控代码"
    _insert_fact(store, sid, content, importance=0.9, now=now)

    fired = AttentionEngine(BigramLexicalScorer()).evaluate_background_candidates(
        store, sid, content, "提交代码", now
    )

    assert len(fired) == 1
    assert fired[0].score >= BG_BASE_FLOOR
    assert fired[0].content == content


# ----------------------------------------------------------------------
# 2. 精排双阶段：LRU / 熔断 / 429 静默 / 金丝雀
# ----------------------------------------------------------------------
def _build_rerank_env(store: GNWStore, clock: VirtualClock, sid: str, *, rerank_call, max_daily: int = 300):
    now = clock.now()
    _insert_fact(store, sid, "飞控姿态解算的卡尔曼滤波过程噪声协方差矩阵还没做温漂标定", importance=0.9, now=now)
    _insert_fact(store, sid, "我对青霉素过敏，吃药前一定先看说明书", importance=0.9, now=now)
    return RerankEmbeddingScorer(
        _TopicEmbedder(),
        rerank_api_key="offline-test-key",
        max_daily_rerank_calls=max_daily,
        clock=clock,
        rerank_call=rerank_call,
    )


def test_rerank_lru_second_call_makes_zero_requests(store: GNWStore, clock: VirtualClock) -> None:
    """同一 query + 同一候选集合二次调用：缓存命中，0 次精排请求、0 次向量请求。"""
    sid = "s_rerank_lru"
    calls: list[list[str]] = []

    def fake_rerank(query, documents):
        calls.append(list(documents))
        return [0.72 if "卡尔曼" in doc else 0.01 for doc in documents]

    scorer = _build_rerank_env(store, clock, sid, rerank_call=fake_rerank)
    query = "推进电赛四旋翼飞控姿态解算调试"

    first = scorer.score_background(store, sid, query)
    http_after_first = scorer.http_requests
    second = scorer.score_background(store, sid, query)

    assert len(calls) == 1, "第二次必须全走缓存"
    assert scorer.rerank_cache_hits == 1
    assert scorer.http_requests == http_after_first
    assert [r.id for r, _ in first] == [r.id for r, _ in second]
    # 粗排余弦 0.0 的青霉素记录必须在粗排阶段就被 0.35 floor 挡掉，不进精排 documents
    assert all("青霉素" not in doc for doc in calls[0])


def test_rerank_daily_circuit_breaker_degrades_silently(store: GNWStore, clock: VirtualClock) -> None:
    """每日上限 2 次：第 3 次熔断，返回 [] 并落一条降级审计，绝不抛错打断 tick。"""
    sid = "s_rerank_budget"

    def fake_rerank(query, documents):
        return [0.72 for _ in documents]

    scorer = _build_rerank_env(store, clock, sid, rerank_call=fake_rerank, max_daily=2)
    # 用不同 query 绕开 LRU，确保真的发三次
    results = [
        scorer.score_background(store, sid, "推进电赛四旋翼飞控姿态解算调试"),
        scorer.score_background(store, sid, "四旋翼飞控姿态解算再确认"),
        scorer.score_background(store, sid, "飞控姿态解算温漂标定进度"),
    ]

    assert results[0] and results[1]
    assert results[2] == []
    assert scorer.rerank_degraded == 1
    logs = [r.content for r in store.list_ignition_logs(sid)]
    assert "rerank:degraded_silent" in logs


def test_rerank_429_degrades_silently_not_fake_cosine(
    store: GNWStore, clock: VirtualClock, monkeypatch: pytest.MonkeyPatch
) -> None:
    """429 必须静默返回 []，绝不拿粗排余弦冒充 rerank 分去碰 0.046 门禁。"""
    sid = "s_rerank_429"

    class _FakeResponse:
        status_code = 429

        def raise_for_status(self):
            request = httpx.Request("POST", "https://example.invalid/v1/rerank")
            raise httpx.HTTPStatusError("429 Too Many Requests", request=request, response=httpx.Response(429, request=request))

        def json(self):
            return {}

    class _FakeClient:
        def __init__(self, *args, **kwargs):
            pass

        def __enter__(self):
            return self

        def __exit__(self, *exc):
            return False

        def post(self, *args, **kwargs):
            return _FakeResponse()

    monkeypatch.setattr(attention_mod.httpx, "Client", _FakeClient)

    scorer = _build_rerank_env(store, clock, sid, rerank_call=None)
    scorer._rerank_call = None  # 强制走真实 HTTP 分支

    assert scorer.score_background(store, sid, "推进电赛四旋翼飞控姿态解算调试") == []
    assert scorer.rerank_degraded == 1
    assert scorer.rerank_cache_hits == 0
    assert "rerank:degraded_silent" in [r.content for r in store.list_ignition_logs(sid)]


def test_canary_passes_with_healthy_scores(store: GNWStore, clock: VirtualClock) -> None:
    sid = "s_canary_ok"
    scorer = _build_rerank_env(
        store, clock, sid, rerank_call=lambda q, docs: [0.55, 0.001]
    )

    result = scorer.run_canary_probe()

    assert result["ok"] is True
    assert result["positive"] == pytest.approx(0.55, abs=1e-6)
    assert result["negative"] == pytest.approx(0.001, abs=1e-6)
    assert scorer.rerank_disabled is False


@pytest.mark.parametrize(
    "scores, reason",
    [
        ([0.02, 0.001], "正例被压到门禁以下（模型漂移/换模型）"),
        ([0.55, 0.30], "负例越噪声地板（服务端不再是同一空间）"),
    ],
)
def test_canary_drift_disables_rerank(
    store: GNWStore, clock: VirtualClock, scores: list[float], reason: str
) -> None:
    sid = "s_canary_drift"
    scorer = _build_rerank_env(store, clock, sid, rerank_call=lambda q, docs: list(scores))

    result = scorer.run_canary_probe()

    assert result["ok"] is False, reason
    assert scorer.rerank_disabled is True
    # 熔断后车道三一律静默，不再发任何请求
    before = scorer.rerank_requests
    assert scorer.score_background(store, sid, "推进电赛四旋翼飞控姿态解算调试") == []
    assert scorer.rerank_requests == before


def test_resolve_scorer_rerank_requires_credentials(monkeypatch: pytest.MonkeyPatch) -> None:
    """缺精排凭证时必须显式失败，不得静默降级成别的轨。"""
    for key in ("GNW_RERANK_API_KEY", "GNW_EMBED_API_KEY", "GNW_RERANK_MODEL", "GNW_RERANK_BASE_URL"):
        monkeypatch.delenv(key, raising=False)

    with pytest.raises(RuntimeError, match="精排凭证"):
        resolve_scorer("rerank", embedder=_TopicEmbedder())

    # auto 不自动选 rerank
    scorer, mode, _ = resolve_scorer("auto", embedder=_TopicEmbedder())
    assert mode == "embedding"
    assert not isinstance(scorer, RerankEmbeddingScorer)


# ----------------------------------------------------------------------
# 3. 车道一 M1：score = rel，不乘 D/I/U
# ----------------------------------------------------------------------
def test_lane1_opt_d_formula_is_rel_gamma_times_tempered_importance(
    store: GNWStore, clock: VirtualClock
) -> None:
    """选项 D：`score = rel^γ · ((1-w_I) + w_I·I)`，且排序分不等于纯余弦（与 M1 区分）。"""
    sid = "s_lane1_formula"
    now = clock.now()
    rec = _insert_fact(store, sid, "飞控姿态解算的卡尔曼滤波过程噪声协方差矩阵还没做温漂标定",
                       importance=0.85, now=now)
    engine = AttentionEngine(_FixedUserScorer([(rec, 0.60)]))

    cands = engine.score_user_candidates(store, sid, "飞控姿态解算温漂", now)

    assert len(cands) == 1
    expected = (0.60 ** LANE1_GAMMA) * ((1.0 - LANE1_W_I) + LANE1_W_I * 0.85)
    assert cands[0].score == pytest.approx(expected, rel=1e-12)
    # 关键区分：选项 D 的分数不等于余弦本身，也不等于旧乘积（base 里不含 D/U）
    assert cands[0].score != pytest.approx(0.60, rel=1e-6)


def test_lane1_ignores_recency_decay_so_old_memory_is_not_punished(
    store: GNWStore, clock: VirtualClock
) -> None:
    """30 天老化不再扣分（D≡1）：同 rel、同 importance 的新旧记忆排序分必须完全相等。"""
    sid = "s_lane1_age"
    now = clock.now()
    fresh = _insert_fact(store, sid, "新记下的飞控标定事项", importance=0.7, now=now)
    stale = _insert_fact(store, sid, "三十天前记下的飞控标定事项", importance=0.7, now=now - 30 * 24 * 3600)
    engine = AttentionEngine(_FixedUserScorer([(fresh, 0.55), (stale, 0.55)]))

    cands = engine.score_user_candidates(store, sid, "飞控标定", now)

    scores = {c.record.id: c.score for c in cands}
    assert scores[fresh.id] == pytest.approx(scores[stale.id], rel=1e-12)
    # 旧公式下 stale 会因 exp(-0.05*720)≈0 而明显更低，这里必须相等才说明 D 已退出打分
    assert scores[stale.id] > 0.0


def test_lane1_ignores_urgency_so_unrelated_due_task_cannot_hijack_slot(
    store: GNWStore, clock: VirtualClock
) -> None:
    """U 不参与打分：临期但与查询无关的任务不能靠 urgency 抢槽。"""
    sid = "s_lane1_urgency"
    now = clock.now()
    rec_plain = _insert_fact(store, sid, "飞控姿态解算备忘", importance=0.6, now=now)
    rec_due = store.insert_record(
        Record(
            session_id=sid,
            kind=RecordKind.TASK,
            content="交电赛报名表",
            importance=0.6,
            due_at=now + 300,  # 5 分钟后到期，urgency≈0.98
            last_accessed_at=now,
            created_at=now,
        )
    )
    engine = AttentionEngine(_FixedUserScorer([(rec_plain, 0.55), (rec_due, 0.55)]))

    cands = engine.score_user_candidates(store, sid, "飞控姿态解算", now)

    scores = {c.record.id: c.score for c in cands}
    assert scores[rec_due.id] == pytest.approx(scores[rec_plain.id], rel=1e-12)


def test_lane1_importance_prior_lets_own_fact_beat_generic_commonsense(
    store: GNWStore, clock: VirtualClock
) -> None:
    """高重要度目标必须压过低重要度的更高余弦常识（这正是 M1 在压测里丢掉的能力）。"""
    sid = "s_lane1_imp"
    now = clock.now()
    own = _insert_fact(store, sid, "我对青霉素类抗生素严重过敏", importance=0.85, now=now)
    common = _insert_fact(store, sid, "消炎药分为抗生素和抗炎药两类", importance=0.62, now=now)
    # 常识余弦更高（0.6392），自有事实更低（0.5671）——复刻 REC_02 的真实几何
    engine = AttentionEngine(_FixedUserScorer([(own, 0.5671), (common, 0.6392)]))

    cands = engine.score_user_candidates(store, sid, "开消炎药有什么不能碰的", now)

    assert len(cands) == 2
    assert cands[0].record.id == own.id, "重要度先验没能把自有事实排到前面"


def test_lane1_floor_is_single_point_and_does_not_second_truncate(
    store: GNWStore, clock: VirtualClock
) -> None:
    """门禁单点生效：min_sim_floor=0.45 时 rel=0.47 必须能进候选（旧版会被 0.48 二次截断）。"""
    sid = "s_lane1_floor"
    now = clock.now()
    lo = 0.47
    vec = [lo, math.sqrt(max(0.0, 1.0 - lo * lo))]
    table = {"门禁边界测试": [1.0, 0.0], "rel=0.47 的记忆": vec}
    store.insert_record(
        Record(
            session_id=sid,
            kind=RecordKind.FACT,
            content="rel=0.47 的记忆",
            importance=0.6,
            last_accessed_at=now,
            created_at=now,
        )
    )
    scorer = EmbeddingScorer(_CosEmbedder(table), min_sim_floor=0.45, clock=clock)
    engine = AttentionEngine(scorer)

    cands = engine.score_user_candidates(store, sid, "门禁边界测试", now)

    assert len(cands) == 1
    assert cands[0].relevance == pytest.approx(lo, abs=5e-3)
    # 若内核仍有 `rel < USER_SIM_FLOOR: continue`，这条会被静默丢掉
    assert cands[0].score > 0.0


# ----------------------------------------------------------------------
# 4. 写入门禁 + due_in_minutes 确定性换算
# ----------------------------------------------------------------------
def _apply(store: GNWStore, clock: VirtualClock, candidates) -> tuple[list[str], list[str], list[str]]:
    engine = GNWEngine(store, ScriptedMockAdapter())
    return engine._apply_state_proposals(
        session_id="s_guard",
        proposal=WorkspaceUpdateProposal(memory_candidates=candidates),
        allowed_invalidate_ids=set(),
        now_epoch=clock.now(),
    )


def test_write_guard_blocks_low_importance_fact(store: GNWStore, clock: VirtualClock) -> None:
    """fact + importance < 0.50：不建记忆，只留审计日志。"""
    _, _, created = _apply(
        store, clock,
        [MemoryProposal(kind="fact", content="今天地铁上很挤", importance=0.30)],
    )

    assert created == []
    assert store.list_active_memories("s_guard", kind=RecordKind.FACT) == []
    logs = [r for r in store.list_ignition_logs("s_guard") if r.content == "write_guard:fact_low_importance"]
    assert len(logs) == 1
    assert logs[0].meta["blocked_content"] == "今天地铁上很挤"
    assert logs[0].meta["floor"] == FACT_MIN_IMPORTANCE


def test_write_guard_floor_is_inclusive(store: GNWStore, clock: VirtualClock) -> None:
    """importance 恰为 0.50 放行，0.49 拦截。"""
    _, _, blocked = _apply(store, clock, [MemoryProposal(kind="fact", content="随口问了一句天气", importance=0.49)])
    _, _, passed = _apply(store, clock, [MemoryProposal(kind="fact", content="IMU 零偏需要温补标定", importance=0.50)])

    assert blocked == []
    assert len(passed) == 1


def test_write_guard_does_not_touch_tasks(store: GNWStore, clock: VirtualClock) -> None:
    """任务不受 0.50 写入门禁约束（拦的是闲聊流水账，不是待办）。"""
    _, _, created = _apply(
        store, clock,
        [MemoryProposal(kind="task", content="提交电赛飞控代码", importance=0.20, due_in_minutes=90)],
    )
    assert len(created) == 1


def test_due_in_minutes_converts_deterministically(store: GNWStore, clock: VirtualClock) -> None:
    """due_in_minutes=90 → due_at = now + 5400s，精确到秒，不受模型绝对时间估算影响。"""
    _, _, created = _apply(
        store, clock,
        [MemoryProposal(kind="task", content="提交电赛飞控代码", importance=0.9, due_in_minutes=90)],
    )
    rec = store.get_record(created[0])
    assert rec is not None
    assert rec.due_at == pytest.approx(T0 + 90 * 60.0, abs=1e-9)


def test_due_in_minutes_overrides_absolute_due_at(store: GNWStore, clock: VirtualClock) -> None:
    """两者都给时以相对分钟为准——这是刻意规定的优先级。"""
    _, _, created = _apply(
        store, clock,
        [MemoryProposal(kind="task", content="复核卡尔曼协方差", importance=0.9, due_at=T0 + 99 * 3600, due_in_minutes=30)],
    )
    rec = store.get_record(created[0])
    assert rec is not None
    assert rec.due_at == pytest.approx(T0 + 30 * 60.0, abs=1e-9)


def test_absolute_due_at_still_used_when_no_relative(store: GNWStore, clock: VirtualClock) -> None:
    _, _, created = _apply(
        store, clock,
        [MemoryProposal(kind="task", content="复核卡尔曼协方差", importance=0.9, due_at=T0 + 99 * 3600)],
    )
    rec = store.get_record(created[0])
    assert rec is not None
    assert rec.due_at == pytest.approx(T0 + 99 * 3600, abs=1e-9)
