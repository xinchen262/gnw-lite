"""验证升级后的刺激纪律是否有牙：把上一轮的坏刺激喂给新前置断言，应当被拒绝。"""
from __future__ import annotations

import math
import tempfile
from pathlib import Path

from gnw_lite.attention import compute_lexical_relevance
from gnw_lite.models import Record, RecordKind, VirtualClock
from gnw_lite.store import GNWStore

clock = VirtualClock()
t0 = clock.now()
store = GNWStore(Path(tempfile.mkdtemp()) / "p6.db", clock=clock)

def bg_score(rel, I):
    return math.sqrt(rel) * (0.35 + 0.45*I + 0.20*0.20)

print("=== A. 旧门禁2坏刺激 vs 新前置断言 isclose(R,0.80) ===")
old_gate2 = [
    ("飞行控制参数整定与滤波配置", "调整飞行控制参数配置"),
    ("嵌入式串口中断接收缓冲设计", "优化嵌入式串口缓冲设计"),
    ("视觉里程计特征点光流追踪模块", "测试视觉里程计光流模块"),
]
rejected = 0
for fact, goal in old_gate2:
    rec = Record(session_id="s", kind=RecordKind.FACT, content=fact, importance=0.85,
                 last_accessed_at=t0-48*3600, created_at=t0-48*3600)
    R = compute_lexical_relevance(goal, rec)
    S = bg_score(R, 0.85)
    passes = math.isclose(R, 0.80, abs_tol=1e-9) and S >= 0.65
    rejected += (not passes)
    print(f"  R={R:.4f} S={S:.4f} -> 新前置断言 {'通过' if passes else '拒绝（坏刺激被拦截）'}")
print(f"  结论: {rejected}/{len(old_gate2)} 条旧坏刺激会被新纪律在构造期拒绝")

print()
print("=== B. 旧门禁3坏刺激 vs 新前置断言 isclose(R,1.0) ===")
goal3 = "推进季度飞行器研发总结报告"
rec3 = Record(session_id="s", kind=RecordKind.FACT, content="飞行器研发总结报告关键模块指标_0",
              importance=0.90, last_accessed_at=t0-72*3600, created_at=t0-72*3600)
R3 = compute_lexical_relevance(goal3, rec3)
S3 = bg_score(R3, 0.90)
passes3 = math.isclose(R3, 1.0, abs_tol=1e-9) and S3 >= 0.65
print(f"  R={R3:.4f} S={S3:.4f} -> 新前置断言 {'通过' if passes3 else '拒绝（零点火空转刺激被拦截）'}")