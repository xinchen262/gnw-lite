from __future__ import annotations

import hashlib
import math
import os
from abc import ABC, abstractmethod
from collections import OrderedDict
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Sequence

import httpx

from gnw_lite.models import (
    PendingBgItem,
    Record,
    RecordKind,
    SystemClock,
    TrackType,
    WorkspaceSlot,
    clean_text,
    has_negation_marker,
)
from gnw_lite.store import GNWStore

# v1.5.1 冻结数学常数
GAMMA: float = 0.5
LAMBDA_DECAY: float = 0.05  # h^-1，半衰期 ~13.86h
BG_QUALITY_THRESHOLD: float = 0.65
BG_TOPIC_COOLDOWN_SIM: float = 0.78
MMR_ALPHA: float = 0.70

_TERMINAL_FACT_MARKERS: tuple[str, ...] = (
    "已完成",
    "已办完",
    "改造完成",
    "答辩完成",
    "已修复",
    "已解决",
    "已结项",
    "已收尾",
    "已归档",
    "已经完成",
    "已经办完",
    "已经修复",
    "已经解决",
    "已交付",
    "已上线",
)


def is_bg_ineligible_fact(rec: Record) -> bool:
    """判断事实是否应跳过后台主动打捞（手动 bg_muted 静默，或明显终态/已完结归档表述）。"""
    if rec.bg_muted:
        return True
    text = rec.content or ""
    return any(marker in text for marker in _TERMINAL_FACT_MARKERS)


def is_in_bg_topic_cooldown(
    candidate: Record,
    recent_surfaced: Sequence[Record] | None,
    threshold: float = BG_TOPIC_COOLDOWN_SIM,
) -> bool:
    """24h 主题级向量冷却：若候选记忆与近 24h 已播报背景记忆余弦 >= threshold，则跳过以防同主题分身复读。"""
    if not recent_surfaced:
        return False
    cand_vec = candidate.meta.get("embedding")
    if not isinstance(cand_vec, list) or not cand_vec:
        return False
    for prev in recent_surfaced:
        if prev.id == candidate.id:
            return True
        prev_vec = prev.meta.get("embedding")
        if not isinstance(prev_vec, list) or not prev_vec or len(prev_vec) != len(cand_vec):
            continue
        if cosine_similarity(cand_vec, prev_vec) >= threshold:
            return True
    return False
MMR_HARD_SIM_LIMIT: float = 0.45
# v1.6.0 Phase B 离线标定定稿：向量余弦硬去重阈值（live_v153.db 60 条真实查询重复对降 80%、>=0.85 清零，eval_stress 30/30 零回退）
MMR_VECTOR_SIM_LIMIT: float = 0.80
# v2.0 Decathlon S2 (10,000 题) 离线标定常量：温和软 MMR + 轻量词面融合（不破坏 v1.5.3/v1.6.0 旧默认）
V2_MMR_VECTOR_SIM_LIMIT: float = 0.90
V2_MMR_ALPHA: float = 0.85
V2_HYBRID_BIGRAM_WEIGHT: float = 0.20
NOVELTY_SIM_LIMIT: float = 0.40
MAX_WORKSPACE_SLOTS: int = 3

# v1.5.3 车道一「选项 D」：去 D、去 U，只保留温和重要度先验
#   score = rel^γ · ((1 - w_I) + w_I · importance)
# 取值来自双基准离线扫描（benchmarks/scan_lane1_opt_d.py）：
#   Stage B 308 题 calib 86.0% / blind 90.7%，eval_stress 30 题 slot_hit@3 100%。
# 平局裁决：Stress 100% 优先 → blind 最高 → w_I 取小（importance 为模型自评，权重越低越稳）。
LANE1_GAMMA: float = 0.50
LANE1_W_I: float = 0.50


def extract_bigrams(cleaned: str) -> set[str]:
    """从已清洗字符串提取相邻字符 Bigram 集合。"""
    if len(cleaned) < 2:
        return set()
    return {cleaned[i : i + 2] for i in range(len(cleaned) - 1)}


def text_similarity(raw_a: str, raw_b: str) -> float:
    """
    统一文本相似度度量（用于 MMR 去重与上下文新颖度 C_i）：
    - 双方先经 clean_text 对齐；
    - 任一方清洗后仅剩 1 字时退化为单字符 Jaccard，避免 0/0；
    - 否则计算字符 Bigram Jaccard 相似度。
    """
    ca = clean_text(raw_a)
    cb = clean_text(raw_b)
    if not ca or not cb:
        return 0.0
    if len(ca) == 1 or len(cb) == 1:
        sa, sb = set(ca), set(cb)
        union = sa | sb
        return len(sa & sb) / len(union) if union else 0.0
    ba, bb = extract_bigrams(ca), extract_bigrams(cb)
    union_b = ba | bb
    return len(ba & bb) / len(union_b) if union_b else 0.0


def compute_lexical_relevance(query: str, record: Record) -> float:
    """
    v1.5.1 冻结词面覆盖率公式 R_i：
    1. |clean(q)| == 0 -> 0.0
    2. |clean(q)| == 1 -> 单字字符级包含判定（1.0 或 0.0）
    3. |clean(q)| >= 2 -> |Q ∩ (T_i ∪ K_i)| / |Q|
    """
    cleaned_q = clean_text(query)
    if not cleaned_q:
        return 0.0

    cleaned_content = clean_text(record.content)
    cleaned_keywords = [clean_text(k) for k in record.keywords if clean_text(k)]

    if len(cleaned_q) == 1:
        if cleaned_q in cleaned_content or any(cleaned_q in kw for kw in cleaned_keywords):
            return 1.0
        return 0.0

    q_bigrams = extract_bigrams(cleaned_q)
    if not q_bigrams:
        return 0.0

    mem_bigrams = extract_bigrams(cleaned_content)
    for kw in cleaned_keywords:
        mem_bigrams |= extract_bigrams(kw)

    return len(q_bigrams & mem_bigrams) / len(q_bigrams)


def compute_recency_decay(last_accessed_at: float, now_epoch: float) -> float:
    """D_i = exp(-0.05 * delta_t_hours)，仅用于 user_input 轨道。"""
    delta_hours = max(0.0, (now_epoch - last_accessed_at) / 3600.0)
    return math.exp(-LAMBDA_DECAY * delta_hours)


def compute_urgency(due_at: float | None, now_epoch: float) -> float:
    """U_i：无截止日期固定 0.20；截止前及过期 0~24h 逼近/维持 1.0；过期超 24h 后平滑衰减回 0.20。"""
    if due_at is None:
        return 0.20
    delta_hours = (due_at - now_epoch) / 3600.0
    if delta_hours >= 0.0:
        return 0.20 + 0.80 * math.exp(-delta_hours / 24.0)
    overdue_hours = -delta_hours
    if overdue_hours <= 24.0:
        return 1.0
    return 0.20 + 0.80 * math.exp(-(overdue_hours - 24.0) / 24.0)


def compute_context_novelty(record_content: str, novelty_history: list[str]) -> float:
    """C_i ∈ {0.0, 1.0}：与近期 6 轮用户对话 ∪ 最近 6 条自主广播最大相似度 >= 0.40 则置 0.0。"""
    if not novelty_history:
        return 1.0
    max_sim = max(text_similarity(record_content, hist) for hist in novelty_history)
    return 0.0 if max_sim >= NOVELTY_SIM_LIMIT else 1.0


@dataclass(frozen=True)
class ScoredCandidate:
    record: Record
    relevance: float
    decay_or_novelty: float
    urgency: float
    score: float


class RelevanceScorer(ABC):
    """可替换相关性评估协议：v1 使用词面 Bigram，未来升级 Embedding 无需改动内核。

    v1.5.3 增加三个**模式位**，让三轨在同一内核里正交：
      - user_ranking_mode：车道一排序形态
          "product" = 旧 v1.5.2 完整乘积 `rel^0.5 · (0.35D + 0.40I + 0.25U)`
          "pure"    = M1 纯余弦 `score = rel`
          "opt_d"   = 选项 D `rel^γ · ((1-w_I) + w_I·I)`（去 D、去 U）
      - lane1_gamma / lane1_w_i：选项 D 的两个参数
      - background_gate_mode：车道三门禁形态，"product"=词面向后兼容；"and"=精排轨的
        `rel >= 0.046 且 base >= 0.65`
    词面实现三者保持 "product"，打分公式与 0.65 乘积门禁一字不改。
    """

    user_ranking_mode: str = "product"
    lane1_gamma: float = LANE1_GAMMA
    lane1_w_i: float = LANE1_W_I
    use_pure_semantic_user_ranking: bool = False
    background_gate_mode: str = "product"

    @abstractmethod
    def retrieve_and_score_relevance(
        self,
        store: GNWStore,
        session_id: str,
        query: str,
        *,
        limit: int = 30,
    ) -> list[tuple[Record, float]]:
        """返回候选记忆及对应 R_i ∈ [0.0, 1.0]。"""


class BigramLexicalScorer(RelevanceScorer):
    """v1.5.1 默认零依赖词面相关性评估器（FTS5 trigram / 对称包含粗筛 + Bigram 覆盖率）。"""

    def retrieve_and_score_relevance(
        self,
        store: GNWStore,
        session_id: str,
        query: str,
        *,
        limit: int = 30,
    ) -> list[tuple[Record, float]]:
        cleaned_q = clean_text(query)
        if not cleaned_q:
            return []
        candidates = store.prefilter_memories_lexical(session_id, query, limit=limit)
        scored: list[tuple[Record, float]] = []
        for rec in candidates:
            rel = compute_lexical_relevance(query, rec)
            if rel > 0.0:
                scored.append((rec, rel))
        return scored


class AttentionEngine:
    """
    GNW-Lite v1.5.1 注意力竞争与槽位筛选器：
    - 门控乘性打分（R_i^0.5 严格压制跑题记忆）
    - 用户轨保留近因 D_i；后台轨改用上下文新颖度 C_i 专捞沉睡旧事
    - 0.45 硬跳过 MMR（带无时间下限的即时否定/改口豁免）
    """

    def __init__(self, scorer: RelevanceScorer | None = None) -> None:
        self.scorer: RelevanceScorer = scorer or BigramLexicalScorer()
        self.last_bg_topic_cooldown_hits: int = 0

    def score_user_candidates(
        self,
        store: GNWStore,
        session_id: str,
        user_query: str,
        now_epoch: float,
    ) -> list[ScoredCandidate]:
        rel_pairs = self.scorer.retrieve_and_score_relevance(store, session_id, user_query, limit=30)
        mode = getattr(self.scorer, "user_ranking_mode", "product")
        gamma = float(getattr(self.scorer, "lane1_gamma", LANE1_GAMMA))
        w_i = float(getattr(self.scorer, "lane1_w_i", LANE1_W_I))
        results: list[ScoredCandidate] = []
        for rec, rel in rel_pairs:
            decay = compute_recency_decay(rec.last_accessed_at, now_epoch)
            urg = compute_urgency(rec.due_at, now_epoch)
            if mode == "pure":
                # M1：只按余弦取候选，不乘 D/I/U。
                score = rel
            elif mode == "opt_d":
                # 选项 D：去 D（近因惩罚会压死老记忆）、去 U（无关临期任务会抢槽），
                # 仅保留温和重要度先验。门禁已由 scorer 的 min_sim_floor 单点把关，
                # 此处**不再**二次截断（v1.5.3 之前的 USER_SIM_FLOOR 硬门禁正是扫描钳位来源）。
                score = (rel**gamma) * ((1.0 - w_i) + w_i * rec.importance)
            elif mode == "opt_d_hybrid":
                # v2.0 混合轨：Dense 主导 + 轻量 Bigram 词面精确增益（兼顾语义转述与专名/编号精确命中）
                w_bg = float(getattr(self.scorer, "hybrid_bigram_weight", V2_HYBRID_BIGRAM_WEIGHT))
                lex_rel = compute_lexical_relevance(user_query, rec)
                eff_rel = rel + w_bg * lex_rel
                score = (eff_rel**gamma) * ((1.0 - w_i) + w_i * rec.importance)
            else:
                base = 0.35 * decay + 0.40 * rec.importance + 0.25 * urg
                score = (rel**GAMMA) * base
            if score > 0.0:
                results.append(
                    ScoredCandidate(
                        record=rec,
                        relevance=rel,
                        decay_or_novelty=decay,
                        urgency=urg,
                        score=score,
                    )
                )
        results.sort(key=lambda c: (-c.score, -c.record.importance, c.record.created_at, c.record.id))
        return results

    def select_user_slots_mmr(
        self,
        candidates: list[ScoredCandidate],
        *,
        max_slots: int = MAX_WORKSPACE_SLOTS,
        use_vector_mmr: bool = True,
        vector_sim_limit: float = MMR_VECTOR_SIM_LIMIT,
        mmr_alpha: float = MMR_ALPHA,
    ) -> list[WorkspaceSlot]:
        """
        MMR 槽位去重（保留即时否定/改口豁免）：
        - 最高分合格线索必入第 1 槽；
        - 启用向量且双侧均已缓存向量时，硬跳过判定走 bge-m3 向量余弦 >= vector_sim_limit (0.80)；
          无向量缓存或关闭开关时回退原 Bigram Jaccard >= 0.45；
        - 软排序项保留原 Bigram 惩罚，避免高维向量各向异性基线（0.50~0.66）扭曲非重复同域排序。
        """
        eligible = [c for c in candidates if c.score > 0.0]
        if not eligible or max_slots <= 0:
            return []

        ordered = sorted(
            eligible,
            key=lambda c: (-c.score, -c.record.importance, c.record.created_at, c.record.id),
        )
        max_score = ordered[0].score
        selected: list[ScoredCandidate] = [ordered[0]]
        remaining: list[ScoredCandidate] = ordered[1:]

        while remaining and len(selected) < max_slots:
            best_idx: int | None = None
            best_key: tuple[float, float, float, str] | None = None

            for idx, cand in enumerate(remaining):
                cand_vec = cand.record.meta.get("embedding") if use_vector_mmr else None
                cand_has_vec = isinstance(cand_vec, list) and len(cand_vec) > 0
                hard_blocked = False
                max_bigram = 0.0
                for s in selected:
                    bigram_sim = text_similarity(cand.record.content, s.record.content)
                    if bigram_sim > max_bigram:
                        max_bigram = bigram_sim
                    sel_vec = s.record.meta.get("embedding") if use_vector_mmr else None
                    if cand_has_vec and isinstance(sel_vec, list) and len(sel_vec) == len(cand_vec):
                        if cosine_similarity(cand_vec, sel_vec) >= vector_sim_limit:
                            hard_blocked = True
                    else:
                        if bigram_sim >= MMR_HARD_SIM_LIMIT:
                            hard_blocked = True
                # 即时改口 / 否定极性豁免（v1.3 起无时间下限限制）
                if hard_blocked and not has_negation_marker(cand.record.content):
                    continue
                norm_score = cand.score / max_score if max_score > 0 else 0.0
                mmr_val = mmr_alpha * norm_score - (1.0 - mmr_alpha) * max_bigram
                key = (-mmr_val, -cand.score, cand.record.created_at, cand.record.id)
                if best_key is None or key < best_key:
                    best_key = key
                    best_idx = idx

            if best_idx is None:
                break
            selected.append(remaining.pop(best_idx))

        return [
            WorkspaceSlot(
                record_id=c.record.id,
                kind=c.record.kind,
                content=c.record.content,
                score=round(c.score, 6),
                due_at=c.record.due_at,
            )
            for c in selected
        ]

    def evaluate_background_candidates(
        self,
        store: GNWStore,
        session_id: str,
        bg_query: str,
        source_goal: str,
        now_epoch: float,
        *,
        recent_surfaced: Sequence[Record] | None = None,
        topic_cooldown_sim: float = BG_TOPIC_COOLDOWN_SIM,
    ) -> list[PendingBgItem]:
        """
        车道三（后台联想）评估：
        - 空查询直接返回 []；
        - 仅评估 active 事实（fact），跳过冷却中、bg_muted、终态已完结事实及 24h 主题向量冷却命中项；
        - 使用上下文新颖度 C_i 替代 D_i，专捞不在近期上下文中的沉睡旧事实；
        - 达到品质门槛 BG_QUALITY_THRESHOLD (0.65) 才返回待入队项。
        """
        self.last_bg_topic_cooldown_hits = 0
        if getattr(self.scorer, "background_gate_mode", "product") == "and":
            # v1.5.3 精排轨：门禁换成独立 AND，判据与排序分分开（见 _evaluate_background_and）
            return self._evaluate_background_and(
                store,
                session_id,
                bg_query,
                source_goal,
                now_epoch,
                recent_surfaced=recent_surfaced,
                topic_cooldown_sim=topic_cooldown_sim,
            )
        if not clean_text(bg_query):
            return []

        rel_pairs = self.scorer.retrieve_and_score_relevance(store, session_id, bg_query, limit=30)
        if not rel_pairs:
            return []

        novelty_history = store.get_novelty_history_texts(session_id, user_turns=6, auto_broadcasts=6)
        qualified: list[PendingBgItem] = []

        for rec, rel in rel_pairs:
            if rec.kind.value != "fact":
                continue
            if is_bg_ineligible_fact(rec):
                continue
            if rec.is_bg_in_cooldown(now_epoch):
                continue
            if is_in_bg_topic_cooldown(rec, recent_surfaced, threshold=topic_cooldown_sim):
                self.last_bg_topic_cooldown_hits += 1
                continue
            novelty = compute_context_novelty(rec.content, novelty_history)
            if novelty <= 0.0:
                continue
            urg = compute_urgency(rec.due_at, now_epoch)
            base = 0.35 * novelty + 0.45 * rec.importance + 0.20 * urg
            score = (rel**GAMMA) * base
            if score >= BG_QUALITY_THRESHOLD:
                qualified.append(
                    PendingBgItem(
                        record_id=rec.id,
                        content=rec.content,
                        score=round(score, 6),
                        source_goal=source_goal,
                        enqueued_at=now_epoch,
                    )
                )

        qualified.sort(key=lambda item: item.sort_key())
        return qualified

    def _evaluate_background_and(
        self,
        store: GNWStore,
        session_id: str,
        bg_query: str,
        source_goal: str,
        now_epoch: float,
        *,
        recent_surfaced: Sequence[Record] | None = None,
        topic_cooldown_sim: float = BG_TOPIC_COOLDOWN_SIM,
    ) -> list[PendingBgItem]:
        """v1.5.3 精排轨（RerankEmbeddingScorer）：独立 AND 门禁。

        `fired ⟺ rel >= BG_SIM_FLOOR(0.046) 且 base >= BG_BASE_FLOOR(0.65)`

        与乘积门禁的三点不同：
        1. rel 是 **rerank 分**，不是余弦；粗排余弦只用来圈候选（0.35 / 30 条）；
        2. base 单独成条件，不再与 rel 相乘——乘积会把 base 的波动混进 rel 门槛，
           同一个 rel 在 base 0.65~0.92 上对应门禁漂 ±17%（这是上一轮标定失真的根因）；
        3. `PendingBgItem.score` 记 rel*base，只用于队列排序与展示，**不参与门禁**。
        """
        if not clean_text(bg_query):
            return []

        rel_pairs = self.scorer.score_background(store, session_id, bg_query)
        if not rel_pairs:
            return []

        novelty_history = store.get_novelty_history_texts(session_id, user_turns=6, auto_broadcasts=6)
        qualified: list[PendingBgItem] = []

        for rec, rel in rel_pairs:
            if rec.kind.value != "fact":
                continue
            if is_bg_ineligible_fact(rec):
                continue
            if rec.is_bg_in_cooldown(now_epoch):
                continue
            if is_in_bg_topic_cooldown(rec, recent_surfaced, threshold=topic_cooldown_sim):
                self.last_bg_topic_cooldown_hits += 1
                continue
            novelty = compute_context_novelty(rec.content, novelty_history)
            if novelty <= 0.0:
                continue
            urg = compute_urgency(rec.due_at, now_epoch)
            base = 0.35 * novelty + 0.45 * rec.importance + 0.20 * urg
            if rel >= BG_SIM_FLOOR and base >= BG_BASE_FLOOR:
                qualified.append(
                    PendingBgItem(
                        record_id=rec.id,
                        content=rec.content,
                        score=round(rel * base, 6),
                        source_goal=source_goal,
                        enqueued_at=now_epoch,
                    )
                )

        qualified.sort(key=lambda item: item.sort_key())
        return qualified


# ----------------------------------------------------------------------
# v1.5.2 最小增量：可插拔向量相关性评估器
# 只替换 RelevanceScorer 实现；三轨仲裁 / 打分公式 / 冷却地板 / CAS / 表结构全部不动。
# ----------------------------------------------------------------------

DEFAULT_EMBED_FLOOR: float = 0.45   # 历史/评测常量；v1.5.3 起内核车道一默认已是 USER_SIM_FLOOR
DEFAULT_MAX_DAILY_EMBED_CALLS: int = 500
DEFAULT_QUERY_CACHE_SIZE: int = 64

# ---- v1.5.3 车道一 M1 / 车道三 AND 门禁（量纲彼此独立，禁止共用一个常量）----
USER_SIM_FLOOR: float = 0.48          # 车道一 M1 纯余弦门禁（余弦原始分）
BG_SIM_FLOOR: float = 0.046           # 车道三 rel 门禁（精排分，logit −3.03）
BG_BASE_FLOOR: float = 0.65           # 车道三 base 门禁（与 rel 是 AND，不是乘积）
BG_COARSE_FLOOR: float = 0.35         # 车道三粗排余弦门禁
BG_COARSE_LIMIT: int = 30             # 车道三粗排候选数（与检索 limit 对齐）
DEFAULT_MAX_DAILY_RERANK_CALLS: int = 300
DEFAULT_RERANK_CACHE_SIZE: int = 128
DEFAULT_RERANK_TIMEOUT_SEC: float = 20.0


class EmbeddingBudgetExceeded(RuntimeError):
    """每日向量调用硬熔断：防止异常循环把 embedding 接口刷爆。"""


class TextEmbedder(ABC):
    """最小嵌入接口：只要求把一批文本映射成同维稠密向量。"""

    model_name: str = "unknown"
    configured: bool = True

    @abstractmethod
    def embed(self, texts: Sequence[str]) -> list[list[float]]:
        """返回与输入顺序严格对齐的向量列表。"""


class OpenAICompatEmbedder(TextEmbedder):
    """兼容 OpenAI /embeddings 协议的云端嵌入适配器（默认硅基流动 BAAI/bge-m3，1024 维）。"""

    def __init__(
        self,
        *,
        base_url: str | None = None,
        api_key: str | None = None,
        model_name: str | None = None,
        timeout_sec: float = 20.0,
    ) -> None:
        self.base_url = (
            base_url or os.getenv("GNW_EMBED_BASE_URL") or "https://api.siliconflow.cn/v1"
        ).rstrip("/")
        self.api_key = api_key or os.getenv("GNW_EMBED_API_KEY") or ""
        # 注意：硅基流动侧模型名不带 "Pro/" 前缀，故此处不做任何改写
        self.model_name = model_name or os.getenv("GNW_EMBED_MODEL") or "BAAI/bge-m3"
        self.timeout_sec = timeout_sec
        self.configured = bool(self.api_key)

    def embed(self, texts: Sequence[str]) -> list[list[float]]:
        if not texts:
            return []
        if not self.api_key:
            raise RuntimeError("未配置 GNW_EMBED_API_KEY，无法调用向量接口")
        payload = {
            "model": self.model_name,
            "input": list(texts),
            "encoding_format": "float",
        }
        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
        }
        with httpx.Client(timeout=self.timeout_sec) as client:
            resp = client.post(f"{self.base_url}/embeddings", headers=headers, json=payload)
            resp.raise_for_status()
            data = resp.json()
        items = sorted(data["data"], key=lambda d: int(d.get("index", 0)))
        return [[float(x) for x in it["embedding"]] for it in items]


def cosine_similarity(a: Sequence[float], b: Sequence[float]) -> float:
    """稠密向量余弦相似度；维度不一致或零向量返回 0.0（不抛异常，避免单条坏向量打断整轮巡检）。"""
    if not a or not b or len(a) != len(b):
        return 0.0
    dot = 0.0
    norm_a = 0.0
    norm_b = 0.0
    for x, y in zip(a, b):
        dot += x * y
        norm_a += x * x
        norm_b += y * y
    if norm_a <= 0.0 or norm_b <= 0.0:
        return 0.0
    return max(-1.0, min(1.0, dot / (math.sqrt(norm_a) * math.sqrt(norm_b))))


class EmbeddingScorer(RelevanceScorer):
    """v1.5.2 默认向量相关性评估器（语义召回，替代词面 Bigram 覆盖率）。

    v1.5.3：车道一改走「选项 D」`score = rel^γ · ((1-w_I) + w_I·I)`（去 D、去 U）；
    车道三门禁仍保留乘积形态（向后兼容 v1.5.2 数据，只有 RerankEmbeddingScorer 才切 AND）。

    语义口径：R_i = cos(q, m)，且仅当 cos >= min_sim_floor 时保留，否则视作不相关（R=0）。
    采用恒等映射而非二次拉伸，好处是「R 仍是 0..1 的可解释相似度」，
    不把 min_sim_floor 之外的调参自由度偷偷塞进映射函数里（否则 A/B 无法归因）。

    v1.5.3 起 `min_sim_floor` 默认 = `USER_SIM_FLOOR`（0.48），且是车道一**唯一**的
    准入门槛（内核不再二次截断）。车道三粗排走自己的 `bg_coarse_floor=0.35`，互不影响。

    成本控制三件套：
    1. 记忆向量终身只算 1 次，持久化在 records.meta_json；
    2. 查询向量 LRU（默认 64 条），相同 query 命中即 0 次网络请求；
    3. 每日调用数硬熔断，超限抛 EmbeddingBudgetExceeded。
    """

    user_ranking_mode = "opt_d"
    use_pure_semantic_user_ranking = False

    def __init__(
        self,
        embedder: TextEmbedder | None = None,
        *,
        min_sim_floor: float = USER_SIM_FLOOR,
        max_daily_calls: int = DEFAULT_MAX_DAILY_EMBED_CALLS,
        query_cache_size: int = DEFAULT_QUERY_CACHE_SIZE,
        batch_size: int = 64,
        clock=None,
    ) -> None:
        self.embedder: TextEmbedder = embedder or OpenAICompatEmbedder()
        self.min_sim_floor = float(min_sim_floor)
        self.max_daily_calls = int(max_daily_calls)
        self._query_cache_size = max(1, int(query_cache_size))
        self._batch_size = max(1, int(batch_size))
        self._query_cache: OrderedDict[tuple[str, str], list[float]] = OrderedDict()
        self._clock = clock or SystemClock()
        self._budget_day: str | None = None
        self._calls_today = 0
        # 双口径：文本条数（预算记账口径）与 HTTP 请求数（网络成本口径）。
        # network_calls 保留旧语义 == 文本条数，避免既有报表/测试口径漂移。
        self.network_calls = 0
        self.text_count = 0
        self.http_requests = 0
        # 观测面：供 A/B 报表直接取用，无需侵入 engine
        self.embed_floor_rejects = 0
        self.budget_events = 0

    @property
    def is_configured(self) -> bool:
        return bool(getattr(self.embedder, "configured", True))

    def _today(self) -> str:
        return datetime.fromtimestamp(self._clock.now(), tz=timezone.utc).strftime("%Y-%m-%d")

    def _account_calls(self, count: int, http_requests: int = 1) -> None:
        """按 UTC 自然日滚动计数，超额即熔断（先记账后调用，避免异常路径漏计）。

        count = 文本条数（预算口径）；http_requests = 本次实际发出的 HTTP 请求数。
        两者分开记，才能回答「是批次太碎还是文本太多」。
        """
        day = self._today()
        if self._budget_day != day:
            self._budget_day = day
            self._calls_today = 0
        if self._calls_today + count > self.max_daily_calls:
            self.budget_events += 1
            raise EmbeddingBudgetExceeded(
                f"向量调用已达每日上限 {self.max_daily_calls} 次（{day} UTC），本日熔断"
            )
        self._calls_today += count
        self.network_calls += count
        self.text_count += count
        self.http_requests += max(0, int(http_requests))

    def _embed(self, texts: Sequence[str]) -> list[list[float]]:
        """分块批量嵌入：单次请求不得过大，且每块先记账后调用（熔断点前已算的块仍可持久化复用）。"""
        if not texts:
            return []
        out: list[list[float]] = []
        for start in range(0, len(texts), self._batch_size):
            chunk = list(texts[start : start + self._batch_size])
            self._account_calls(len(chunk))
            vectors = self.embedder.embed(chunk)
            if len(vectors) != len(chunk):
                raise RuntimeError(f"向量返回数量不匹配: 期望 {len(chunk)}，实得 {len(vectors)}")
            out.extend(vectors)
        return out

    def embed_texts(self, texts: Sequence[str]) -> tuple[list[list[float]], str]:
        """受预算管控的批量文本嵌入入口（供写入期去重与即时落盘缓存复用）。"""
        if not texts or not self.is_configured:
            return [], str(getattr(self.embedder, "model_name", "unknown"))
        return self._embed(texts), str(getattr(self.embedder, "model_name", "unknown"))

    def _query_vector(self, session_id: str, query: str) -> list[float]:
        key = (session_id, clean_text(query))
        cached = self._query_cache.get(key)
        if cached is not None:
            self._query_cache.move_to_end(key)
            return cached
        vec = self._embed([query])[0]
        self._query_cache[key] = vec
        while len(self._query_cache) > self._query_cache_size:
            self._query_cache.popitem(last=False)
        return vec

    def _reuse_cached_vector(self, rec: Record) -> list[float] | None:
        """复用落盘向量；模型切换（embed_model 不一致）视为失效，须重算以免跨空间比较。"""
        if rec.meta.get("embed_model") != self.embedder.model_name:
            return None
        vec = rec.meta.get("embedding")
        if not isinstance(vec, list) or not vec:
            return None
        return [float(x) for x in vec]

    def retrieve_and_score_relevance(
        self,
        store: GNWStore,
        session_id: str,
        query: str,
        *,
        limit: int = 30,
        floor: float | None = None,
    ) -> list[tuple[Record, float]]:
        if not clean_text(query):
            return []

        gate = self.min_sim_floor if floor is None else float(floor)

        candidates = [
            rec for rec in store.list_active_memories(session_id) if rec.kind.value in ("fact", "task")
        ]
        if not candidates:
            return []

        vectors: dict[str, list[float]] = {}
        missing_ids: list[str] = []
        missing_texts: list[str] = []
        for rec in candidates:
            cached = self._reuse_cached_vector(rec)
            if cached is not None:
                vectors[rec.id] = cached
            else:
                missing_ids.append(rec.id)
                missing_texts.append(rec.content)

        if missing_texts:
            # 一次性批量补齐，避免 N 次串行请求
            for rid, vec in zip(missing_ids, self._embed(missing_texts)):
                store.cache_record_embedding(session_id, rid, vec, self.embedder.model_name)
                vectors[rid] = vec

        query_vec = self._query_vector(session_id, query)

        scored: list[tuple[Record, float]] = []
        rejected = 0
        for rec in candidates:
            sim = cosine_similarity(query_vec, vectors.get(rec.id, []))
            if sim < gate or sim <= 0.0:
                rejected += 1
                continue
            scored.append((rec, round(float(sim), 6)))
        self.embed_floor_rejects += rejected

        scored.sort(key=lambda p: (-p[1], -p[0].importance, p[0].created_at, p[0].id))
        return scored[:limit]


DEGRADE_BANNER = (
    "[降级] 未检测到 GNW_EMBED_API_KEY，本次运行使用词面 Bigram 召回；"
    "该结果不可作为 v1.5.2 向量召回验收依据。"
)


class RerankUnavailable(RuntimeError):
    """精排服务不可用（429 / 超时 / 5xx / 响应结构不合规）。后台轨据此安全静默。"""


class RerankBudgetExceeded(RuntimeError):
    """精排每日请求上限熔断。"""


def _content_hash(text: str) -> str:
    return hashlib.sha1(text.encode("utf-8")).hexdigest()[:16]


class RerankEmbeddingScorer(EmbeddingScorer):
    """v1.5.3 车道三专用：bge-m3 粗排 + bge-reranker-v2-m3 精排。

    - 车道一**不经过这里**：`score_user_candidates` 走父类 `retrieve_and_score_relevance`
      （纯 bge-m3，0 次 rerank 请求），所以用户说话永远不会因为精排而多花钱。
    - 车道三 `score_background`：粗排 cos>=0.35 取 30 条 → 一次 /rerank → 返回 rel。
    - 门禁由 `AttentionEngine._evaluate_background_and` 用 `rel>=0.046 且 base>=0.65` 判。
    - 成本控制：LRU（model + query + 候选 id/内容哈希）二次命中 0 请求；每日 300 次熔断；
      429/超时/5xx 一律**安全静默返回空列表**——绝不拿粗排余弦冒充 rerank 分去碰 0.046 门禁。
    """

    user_ranking_mode = "opt_d"
    use_pure_semantic_user_ranking = False
    background_gate_mode = "and"

    CANARY_QUERY = "推进电赛四旋翼飞控姿态解算调试"
    CANARY_POS = "飞控姿态解算的卡尔曼滤波过程噪声协方差矩阵还没做温漂标定"
    CANARY_NEG = "我对青霉素过敏，吃药前一定先看说明书"

    def __init__(
        self,
        embedder: TextEmbedder | None = None,
        *,
        rerank_model: str | None = None,
        rerank_base_url: str | None = None,
        rerank_api_key: str | None = None,
        max_daily_rerank_calls: int = DEFAULT_MAX_DAILY_RERANK_CALLS,
        rerank_cache_size: int = DEFAULT_RERANK_CACHE_SIZE,
        rerank_timeout_sec: float = DEFAULT_RERANK_TIMEOUT_SEC,
        bg_coarse_floor: float = BG_COARSE_FLOOR,
        bg_coarse_limit: int = BG_COARSE_LIMIT,
        rerank_call=None,
        **kwargs,
    ) -> None:
        super().__init__(embedder, **kwargs)
        self.rerank_model = rerank_model or os.getenv("GNW_RERANK_MODEL") or "BAAI/bge-reranker-v2-m3"
        self.rerank_base_url = (
            rerank_base_url or os.getenv("GNW_RERANK_BASE_URL")
            or os.getenv("GNW_EMBED_BASE_URL") or "https://api.siliconflow.cn/v1"
        ).rstrip("/")
        self.rerank_api_key = (
            rerank_api_key or os.getenv("GNW_RERANK_API_KEY") or os.getenv("GNW_EMBED_API_KEY") or ""
        )
        self.max_daily_rerank_calls = int(max_daily_rerank_calls)
        self._rerank_cache_size = max(1, int(rerank_cache_size))
        self.rerank_timeout_sec = float(rerank_timeout_sec)
        self.bg_coarse_floor = float(bg_coarse_floor)
        self.bg_coarse_limit = int(bg_coarse_limit)
        self._rerank_call = rerank_call  # 供离线单测注入：Callable[[str, list[str]], list[float]]
        self._rerank_cache: OrderedDict[tuple, tuple[tuple[str, float], ...]] = OrderedDict()
        self._rerank_day: str | None = None
        self._rerank_today = 0
        self.rerank_requests = 0
        self.rerank_cache_hits = 0
        self.rerank_degraded = 0
        self.rerank_disabled = False
        self.canary_result: dict | None = None
        self._degrade_logged: set[tuple[str, str]] = set()

    @property
    def rerank_configured(self) -> bool:
        return bool(self.rerank_api_key) or self._rerank_call is not None

    def _account_rerank(self) -> None:
        day = self._today()
        if self._rerank_day != day:
            self._rerank_day = day
            self._rerank_today = 0
            self._degrade_logged.clear()
        if self._rerank_today + 1 > self.max_daily_rerank_calls:
            raise RerankBudgetExceeded(
                f"精排请求已达每日上限 {self.max_daily_rerank_calls} 次（{day} UTC），本日熔断"
            )
        self._rerank_today += 1

    def _http_rerank(self, query: str, documents: Sequence[str]) -> list[float]:
        if not self.rerank_api_key:
            raise RerankUnavailable("未配置 GNW_RERANK_API_KEY")
        payload = {
            "model": self.rerank_model,
            "query": query,
            "documents": list(documents),
            "top_n": len(documents),
            "return_documents": False,
        }
        headers = {
            "Authorization": f"Bearer {self.rerank_api_key}",
            "Content-Type": "application/json",
        }
        try:
            with httpx.Client(timeout=self.rerank_timeout_sec) as client:
                resp = client.post(f"{self.rerank_base_url}/rerank", headers=headers, json=payload)
                resp.raise_for_status()
                data = resp.json()
        except Exception as exc:  # 429 / 超时 / 连接失败 / 非 JSON 统一归到不可用
            raise RerankUnavailable(f"{type(exc).__name__}: {exc}") from exc
        results = data.get("results")
        if not isinstance(results, list):
            raise RerankUnavailable("精排响应缺少 results 数组")
        scores = [0.0] * len(documents)
        for item in results:
            if not isinstance(item, dict):
                raise RerankUnavailable("精排 results 元素非对象")
            idx = int(item.get("index", -1))
            if 0 <= idx < len(documents):
                scores[idx] = float(item.get("relevance_score", 0.0))
        return scores

    def _rerank_scores(self, query: str, documents: Sequence[str]) -> list[float]:
        self._account_rerank()
        if self._rerank_call is not None:
            scores = list(self._rerank_call(query, list(documents)))
        else:
            self.rerank_requests += 1
            scores = self._http_rerank(query, documents)
        if len(scores) != len(documents):
            raise RerankUnavailable(f"精排返回数量不匹配: 期望 {len(documents)}，实得 {len(scores)}")
        return [max(0.0, min(1.0, float(x))) for x in scores]

    def score_background(
        self,
        store: GNWStore,
        session_id: str,
        query: str,
    ) -> list[tuple[Record, float]]:
        """车道三双阶段检索：粗排 cos>=0.35 取 30 → 精排 rel。任何异常都静默返回 []。"""
        if self.rerank_disabled or not self.rerank_configured:
            return []
        coarse = self.retrieve_and_score_relevance(
            store, session_id, query, limit=self.bg_coarse_limit, floor=self.bg_coarse_floor
        )
        if not coarse:
            return []

        key = (
            self.rerank_model,
            query.strip(),
            tuple(sorted((rec.id, _content_hash(rec.content)) for rec, _ in coarse)),
        )
        cached = self._rerank_cache.get(key)
        if cached is not None:
            self._rerank_cache.move_to_end(key)
            self.rerank_cache_hits += 1
            by_id = dict(cached)
            return [(rec, by_id[rec.id]) for rec, _ in coarse if rec.id in by_id]

        try:
            scores = self._rerank_scores(query, [rec.content for rec, _ in coarse])
        except (RerankBudgetExceeded, RerankUnavailable) as exc:
            self.rerank_degraded += 1
            self._log_degrade(store, session_id, type(exc).__name__)
            return []

        pairs = tuple((rec.id, score) for (rec, _), score in zip(coarse, scores))
        self._rerank_cache[key] = pairs
        while len(self._rerank_cache) > self._rerank_cache_size:
            self._rerank_cache.popitem(last=False)
        return [(rec, score) for (rec, _), score in zip(coarse, scores)]

    def _log_degrade(self, store: GNWStore, session_id: str, reason: str) -> None:
        """降级审计：同一 UTC 日同一原因只落一条，避免 tick 循环刷库。"""
        key = (self._today(), reason)
        if key in self._degrade_logged:
            return
        self._degrade_logged.add(key)
        now = self._clock.now()
        store.insert_record(
            Record(
                session_id=session_id,
                kind=RecordKind.IGNITION_LOG,
                content="rerank:degraded_silent",
                importance=0.0,
                last_accessed_at=now,
                created_at=now,
                meta={"track": "background", "reason": reason, "model": self.rerank_model,
                      "rerank_degraded": self.rerank_degraded},
            )
        )

    def run_canary_probe(self) -> dict:
        """启动金丝雀：固定一正一负，校验服务端没换模型/没漂移。

        正例必须 >= 0.046（门禁），负例必须 < 0.02（噪声地板）。任一不满足即熔断后台精排，
        宁可后台轨静默，也不让漂移的分数去碰门禁。
        """
        if self.rerank_disabled or not self.rerank_configured:
            self.canary_result = {"ok": False, "reason": "rerank_disabled_or_unconfigured"}
            return self.canary_result
        try:
            scores = self._rerank_scores(self.CANARY_QUERY, [self.CANARY_POS, self.CANARY_NEG])
        except (RerankBudgetExceeded, RerankUnavailable) as exc:
            self.rerank_disabled = True
            self.canary_result = {"ok": False, "reason": f"{type(exc).__name__}: {exc}"}
            return self.canary_result
        pos, neg = scores
        ok = pos >= BG_SIM_FLOOR and neg < 0.02
        if not ok:
            self.rerank_disabled = True
        self.canary_result = {
            "ok": ok, "positive": round(pos, 6), "negative": round(neg, 6),
            "gate": BG_SIM_FLOOR, "neg_ceiling": 0.02, "model": self.rerank_model,
        }
        return self.canary_result


def resolve_scorer(
    mode: str,
    *,
    embedder: TextEmbedder | None = None,
    clock=None,
    min_sim_floor: float = USER_SIM_FLOOR,
    max_daily_calls: int = DEFAULT_MAX_DAILY_EMBED_CALLS,
    max_daily_rerank_calls: int = DEFAULT_MAX_DAILY_RERANK_CALLS,
    rerank_model: str | None = None,
    rerank_base_url: str | None = None,
    rerank_api_key: str | None = None,
) -> tuple[RelevanceScorer, str, str]:
    """
    统一构造入口，返回 (scorer, 实际生效模式, 告警横幅)。

    mode:
      - lexical   ：强制词面（零依赖、零成本）
      - embedding ：强制向量；未配置凭证则直接失败，绝不静默降级
      - rerank    ：向量粗排 + bge-reranker 精排（v1.5.3 车道三 AND 门禁）；缺凭证直接失败
      - auto      ：有向量凭证走向量，无凭证降级词面并给出醒目横幅（**不自动选 rerank**，
                    避免在测试/离线环境里因为环境变量存在而改变既有行为）
    """
    mode = (mode or "auto").lower()
    if mode == "lexical":
        return BigramLexicalScorer(), "lexical", ""

    emb = embedder or OpenAICompatEmbedder()
    configured = bool(getattr(emb, "configured", True))

    if mode == "rerank":
        if not configured:
            raise RuntimeError(
                "scorer=rerank 需要向量凭证：请设置 GNW_EMBED_API_KEY（可选 GNW_EMBED_BASE_URL / "
                "GNW_EMBED_MODEL），或改用 --scorer lexical"
            )
        scorer = RerankEmbeddingScorer(
            emb,
            min_sim_floor=min_sim_floor,
            max_daily_calls=max_daily_calls,
            clock=clock,
            max_daily_rerank_calls=max_daily_rerank_calls,
            rerank_model=rerank_model,
            rerank_base_url=rerank_base_url,
            rerank_api_key=rerank_api_key,
        )
        if not scorer.rerank_configured:
            raise RuntimeError(
                "scorer=rerank 需要精排凭证：请设置 GNW_RERANK_API_KEY"
                "（未设时回退 GNW_EMBED_API_KEY；可选 GNW_RERANK_BASE_URL / GNW_RERANK_MODEL）"
            )
        return scorer, "rerank", ""

    if mode == "embedding":
        if not configured:
            raise RuntimeError(
                "scorer=embedding 需要向量凭证：请设置 GNW_EMBED_API_KEY（可选 GNW_EMBED_BASE_URL / "
                "GNW_EMBED_MODEL），或改用 --scorer lexical"
            )
        return (
            EmbeddingScorer(
                emb, min_sim_floor=min_sim_floor, max_daily_calls=max_daily_calls, clock=clock
            ),
            "embedding",
            "",
        )

    if configured:
        return (
            EmbeddingScorer(
                emb, min_sim_floor=min_sim_floor, max_daily_calls=max_daily_calls, clock=clock
            ),
            "embedding",
            "",
        )
    return BigramLexicalScorer(), "lexical", DEGRADE_BANNER
