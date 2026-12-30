"""GNW-Lite v2.0 零联网离线检索适配器（面向 Decathlon S2 统一评测协议）。

特点：
- 零外部 API 调用、零联网依赖，仅需标准库 + NumPy + gnw_lite.attention；
- 默认主配置 `mode="4d2b"`（4 Dense + 2 Bigram 专槽融合）：在 Decathlon S2 10,000 题
  （BAAI/bge-m3 1024d）实测找齐率 75.70%（相对纯向量净增益 +4.21%）；
- 同时提供 `mode="hybrid_top3"`（Dense + 0.20*Bigram，Top-3 日常书房同款）与 `mode="dense"`。

最小调用示例：
    from gnw_lite.s2_adapter import GNWLiteS2Retriever

    retriever = GNWLiteS2Retriever(mode="4d2b")
    result = retriever.evaluate_room(documents=docs, queries=queries, top_k=6)
"""

from __future__ import annotations

import time
from typing import Any, Literal, Sequence

import numpy as np

from gnw_lite.attention import V2_HYBRID_BIGRAM_WEIGHT, extract_bigrams
from gnw_lite.models import clean_text

AdapterMode = Literal["4d2b", "5d1b", "hybrid_weighted", "dense"]


class GNWLiteS2Retriever:
    """无状态离线房间级检索器：每个隔离场景独立建索引，绝不跨场景泄漏。"""

    def __init__(
        self,
        *,
        mode: AdapterMode = "4d2b",
        bigram_weight: float = V2_HYBRID_BIGRAM_WEIGHT,
    ) -> None:
        self.mode: AdapterMode = mode
        self.bigram_weight: float = float(bigram_weight)

    @staticmethod
    def _bigram_coverage_all(
        query_text: str,
        doc_cleaned: list[str],
        doc_bigrams: list[set[str]],
    ) -> np.ndarray:
        n = len(doc_cleaned)
        cov = np.zeros(n, dtype=np.float64)
        cq = clean_text(query_text)
        if not cq:
            return cov
        if len(cq) == 1:
            for i, dc in enumerate(doc_cleaned):
                if cq in dc:
                    cov[i] = 1.0
            return cov
        qb = extract_bigrams(cq)
        qlen = len(qb)
        if qlen <= 0:
            return cov
        for i, db in enumerate(doc_bigrams):
            inter = len(qb & db)
            if inter > 0:
                cov[i] = inter / qlen
        return cov

    @staticmethod
    def _slot_mix(
        dense_order: np.ndarray,
        lex_order: np.ndarray,
        lex_scores: np.ndarray,
        k_dense: int,
        k_lex: int,
        total_k: int,
    ) -> list[int]:
        out: list[int] = [int(i) for i in dense_order[: min(k_dense, total_k)]]
        seen = set(out)
        lex_added = 0
        for idx in lex_order:
            if len(out) >= total_k or lex_added >= k_lex:
                break
            ii = int(idx)
            if lex_scores[ii] <= 0.0:
                break
            if ii not in seen:
                out.append(ii)
                seen.add(ii)
                lex_added += 1
        # 若词面无有效命中，由 Dense 顺序补齐至 total_k
        for idx in dense_order:
            if len(out) >= total_k:
                break
            ii = int(idx)
            if ii not in seen:
                out.append(ii)
                seen.add(ii)
        return out

    def evaluate_room(
        self,
        documents: Sequence[dict[str, Any]],
        queries: Sequence[dict[str, Any]],
        *,
        top_k: int = 6,
    ) -> dict[str, Any]:
        """按 S2 `evaluate_retrieval` 协议返回单场景全部检索命中。"""
        t_idx0 = time.perf_counter()
        n_docs = len(documents)
        doc_ids = [str(d["id"]) for d in documents]
        doc_texts = [str(d.get("text") or "") for d in documents]
        doc_cleaned = [clean_text(t) for t in doc_texts]
        doc_bigrams = [extract_bigrams(c) for c in doc_cleaned]

        has_vectors = n_docs > 0 and all(isinstance(d.get("vector"), (list, tuple, np.ndarray)) for d in documents)
        if has_vectors:
            d_mat = np.asarray([d["vector"] for d in documents], dtype=np.float32)
            norms = np.linalg.norm(d_mat, axis=1, keepdims=True)
            d_mat = d_mat / np.where(norms > 1e-8, norms, 1.0)
        else:
            d_mat = None
        index_ms = round((time.perf_counter() - t_idx0) * 1000.0, 4)

        results: list[dict[str, Any]] = []
        t_run0 = time.perf_counter()
        for q in queries:
            t_q0 = time.perf_counter()
            qid = str(q["id"])
            q_text = str(q.get("query") or q.get("text") or "")
            k = max(1, min(int(q.get("topK") or top_k), n_docs))

            bg_cov = self._bigram_coverage_all(q_text, doc_cleaned, doc_bigrams)
            bg_order = np.argsort(-bg_cov, kind="stable")

            q_vec_raw = q.get("vector")
            if d_mat is not None and isinstance(q_vec_raw, (list, tuple, np.ndarray)):
                q_vec = np.asarray(q_vec_raw, dtype=np.float32)
                qn = float(np.linalg.norm(q_vec))
                if qn > 1e-8:
                    q_vec = q_vec / qn
                sims = (d_mat @ q_vec).astype(np.float64)
                dense_order = np.argsort(-sims, kind="stable")

                if self.mode == "4d2b":
                    k_lex = min(2, max(1, k // 3))
                    k_dense = max(1, k - k_lex)
                    picked = self._slot_mix(dense_order, bg_order, bg_cov, k_dense, k_lex, k)
                    scores = [float(sims[i]) + 0.1 * float(bg_cov[i]) for i in picked]
                elif self.mode == "5d1b":
                    k_lex = 1 if k >= 2 else 0
                    k_dense = k - k_lex
                    picked = self._slot_mix(dense_order, bg_order, bg_cov, k_dense, k_lex, k)
                    scores = [float(sims[i]) + 0.1 * float(bg_cov[i]) for i in picked]
                elif self.mode == "hybrid_weighted":
                    fused = sims + self.bigram_weight * bg_cov
                    picked = [int(i) for i in np.argsort(-fused, kind="stable")[:k]]
                    scores = [float(fused[i]) for i in picked]
                else:  # "dense"
                    picked = [int(i) for i in dense_order[:k]]
                    scores = [float(sims[i]) for i in picked]
            else:
                picked = [int(i) for i in bg_order[:k] if bg_cov[int(i)] > 0.0]
                scores = [float(bg_cov[i]) for i in picked]

            q_ms = round((time.perf_counter() - t_q0) * 1000.0, 4)
            results.append(
                {
                    "queryId": qid,
                    "hits": [{"id": doc_ids[i], "score": round(s, 6)} for i, s in zip(picked, scores)],
                    "latencyMs": q_ms,
                }
            )

        elapsed_ms = round((time.perf_counter() - t_run0) * 1000.0, 4)
        return {
            "mode": self.mode,
            "indexMs": index_ms,
            "elapsedMs": elapsed_ms,
            "results": results,
        }
