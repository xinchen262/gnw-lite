"""eval_stress.py 离线扫描逻辑的本地自检（零网络、零 API）。

用一个确定性哈希假嵌入器替换真 embedder，跑完整的 30 轮压测管线（mock LLM），
只为验证：向量落盘、查询向量缓存、离线复算、floor=0.45 复现保真、零请求断言 全部可用。
不产出任何验收结论。
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from datetime import datetime, timezone
from pathlib import Path

import gnw_lite.attention as att

import eval_stress


class HashEmbedder(att.TextEmbedder):
    model_name = "fake-hash-64"
    configured = True
    dim = 64

    def __init__(self, *a, **k) -> None:
        pass

    def embed(self, texts):
        out = []
        for t in texts:
            v = [0.0] * self.dim
            for ch in t:
                v[ord(ch) % self.dim] += 1.0
            n = math.sqrt(sum(x * x for x in v)) or 1.0
            out.append([x / n for x in v])
        return out


def main() -> int:
    patch_holder = {"embedder": HashEmbedder()}

    def fake_resolve(mode, **kw):
        scorer = att.EmbeddingScorer(
            patch_holder["embedder"],
            min_sim_floor=kw.get("min_sim_floor", 0.45),
            max_daily_calls=kw.get("max_daily_calls", 1000),
            clock=kw.get("clock"),
        )
        return scorer, "embedding", ""

    eval_stress.resolve_scorer = fake_resolve  # type: ignore[assignment]
    # 自检零网络：凭证预检必须一并绕过，否则在无密钥机器上会先挂在环境上，
    # 把「扫描逻辑是否有问题」和「有没有 key」混成一个错。
    eval_stress._preflight_credentials = lambda: None  # type: ignore[assignment]

    ts = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
    args = argparse.Namespace(
        mode="mock",
        scorer="embedding",
        model="mock",
        base_url=None,
        api_key=None,
        temperature=0.2,
        db=f"data/_selftest_stress_{ts}.db",
        output=f"data/_selftest_stress_{ts}.json",
        embed_floor=0.45,
        embed_max_calls=1000,
    )
    summary = eval_stress.run(args)

    print("\n================ 自检断言 ================")
    ok = True
    scan = summary.get("threshold_scan") or []
    fid = summary.get("scan_fidelity") or {}

    if not scan:
        print("[FAIL] 离线扫描未产出结果")
        return 1
    print(f"[OK] 离线扫描产出 {len(scan)} 档阈值")

    if len({r["top3_recall_rate"] for r in scan}) == 1:
        print("[WARN] 5 档阈值 top3_recall 完全相同，可能 floor 未真正参与过滤")
    else:
        print("[OK] 各档阈值指标有区分度（floor 确实参与过滤）")

    if fid.get("network_delta") != 0:
        print(f"[FAIL] 扫描期间发生 {fid.get('network_delta')} 次网络调用")
        ok = False
    else:
        print(f"[OK] 扫描期间网络调用增量 = {fid.get('network_delta')}（断言通过）")

    match = fid.get("replay_match_at_floor_045", 0)
    total = fid.get("scanned_turns", 0)
    if total and match == total:
        print(f"[OK] floor=0.45 离线复现与实跑槽位完全一致 {match}/{total}")
    else:
        print(f"[WARN] 复现保真 {match}/{total}，不一致样例：{fid.get('replay_mismatch')[:2]}")
        ok = ok and match == total

    # 落盘向量条数：30 会话 × 13 条
    import sqlite3

    conn = sqlite3.connect(summary["db_path"])
    n = conn.execute(
        "SELECT count(*) FROM records WHERE json_extract(meta_json,'$.embedding') IS NOT NULL"
    ).fetchone()[0]
    conn.close()
    print(f"[{'OK' if n == 390 else 'WARN'}] 落盘向量条数 = {n}（期望 390 = 30×13）")

    print(f"\n自检结论: {'全部通过' if ok else '存在失败项'}")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
