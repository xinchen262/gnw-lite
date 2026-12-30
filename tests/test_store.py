from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pytest
from pydantic import ValidationError

from gnw_lite.models import (
    DialogueRole,
    DiscardReason,
    PendingBgItem,
    Record,
    RecordKind,
    RecordStatus,
    TrackType,
    VirtualClock,
    Workspace,
    WorkspaceSlot,
    compute_bg_cooldown_until,
)
from gnw_lite.store import CASConflictError, GNWStore


@pytest.fixture
def clock() -> VirtualClock:
    return VirtualClock(initial_epoch=1_767_225_600.0)  # 2026-01-01 00:00:00 UTC


@pytest.fixture
def store(tmp_path: Path, clock: VirtualClock) -> GNWStore:
    return GNWStore(tmp_path / "gnw_test.db", clock=clock)


def test_patch1_atomic_bg_surface_and_user_hit_cooldown_floor(store: GNWStore, clock: VirtualClock) -> None:
    """
    验证 v1.5.1 补丁 1（冷却地板）与正反馈斩断：
    - 后台播报：bg_surface_count 0->1，last_surfaced_at=t0，且绝不刷新 last_accessed_at；
    - t=2h 用户命中：刷新 last_accessed_at，bg_surface_count 归零，但保留 last_surfaced_at=t0；
    - t=4h 仍在 24h 硬地板内；t=24h 半开边界解除冷却。
    """
    t0 = clock.now()
    rec = store.insert_record(
        Record(
            session_id="s1",
            kind=RecordKind.FACT,
            content="考研数学二重点复习线性代数特征值",
            importance=0.9,
            last_accessed_at=t0 - 48 * 3600,
            created_at=t0 - 48 * 3600,
        )
    )

    # t=0 后台播报
    surfaced = store.record_bg_surface("s1", rec.id)
    assert surfaced is not None
    assert surfaced.bg_surface_count == 1
    assert surfaced.last_surfaced_at == t0
    assert surfaced.last_accessed_at == t0 - 48 * 3600  # 严禁刷新热度
    assert surfaced.is_bg_in_cooldown(t0) is True

    # t=2h 用户主动命中，重置退避阶梯但保留 24h 地板
    clock.advance(hours=2)
    hit_list = store.reset_bg_surface_count_on_user_hit("s1", [rec.id])
    assert len(hit_list) == 1
    hit = hit_list[0]
    assert hit.bg_surface_count == 0
    assert hit.last_accessed_at == t0 + 2 * 3600
    assert hit.last_surfaced_at == t0  # 地板锚点未擦除

    # t=4h 仍处于冷却地板内
    clock.advance(hours=2)
    assert hit.is_bg_in_cooldown(clock.now()) is True
    assert compute_bg_cooldown_until(hit.last_surfaced_at, hit.bg_surface_count) == t0 + 24 * 3600

    # t=24h 半开区间右端点，冷却解除
    clock.advance(hours=20)
    assert hit.is_bg_in_cooldown(clock.now()) is False


def test_patch2_separated_context_and_novelty_windows(store: GNWStore, clock: VirtualClock) -> None:
    """
    验证 v1.5.1 补丁 2（窗口分离）与 6 轮完整问答（12 条消息）语义：
    连续插入 8 条自主提醒后，user_input 对话窗仍完整保留全部 6 轮（12 条）用户与助手消息，
    且新颖度检查集包含全部近期用户对话与最近 6 条自主广播。
    """
    sid = "s_window"
    for i in range(6):
        store.insert_dialogue(sid, role=DialogueRole.USER, content=f"用户第{i + 1}轮问", track=TrackType.USER_INPUT)
        clock.advance(seconds=10)
        store.insert_dialogue(sid, role=DialogueRole.ASSISTANT, content=f"助手第{i + 1}轮答", track=TrackType.USER_INPUT)
        clock.advance(minutes=1)

    for j in range(8):
        store.insert_dialogue(sid, role=DialogueRole.ASSISTANT, content=f"系统第{j + 1}次主动提醒", track=TrackType.BACKGROUND)
        clock.advance(minutes=1)

    user_ctx = store.get_recent_user_dialogues(sid, max_turns=6)
    assert len(user_ctx) == 12
    assert user_ctx[0].content == "用户第1轮问"
    assert user_ctx[-1].content == "助手第6轮答"

    latest_auto = store.get_latest_autonomous_reminder(sid, clock.now(), within_hours=24.0)
    assert latest_auto is not None
    assert latest_auto.content == "系统第8次主动提醒"

    novelty_pool = store.get_novelty_history_texts(sid, user_turns=6, auto_broadcasts=6)
    assert "用户第6轮问" in novelty_pool
    assert "系统第8次主动提醒" in novelty_pool
    assert "系统第3次主动提醒" in novelty_pool
    assert "系统第2次主动提醒" not in novelty_pool


def test_real_multithreaded_cas_contention_and_restart_recovery(tmp_path: Path, clock: VirtualClock) -> None:
    """
    验证高并发真实线程竞争下：
    1. 直接持旧版本 CAS 必抛 CASConflictError；
    2. 4 线程并发执行 40 次 mutate_workspace_with_retry 无丢失更新、无 database is locked；
    3. 进程重启后队列、目标与版本号 100% 恢复且不被新 seed_goal 覆盖。
    """
    db_file = tmp_path / "concurrent.db"
    store1 = GNWStore(db_file, clock=clock)
    ws_a = store1.get_or_create_workspace("s_cas", seed_goal="初始目标")
    ws_b = store1.get_or_create_workspace("s_cas")

    store1.compare_and_swap_workspace(ws_a.model_copy(update={"current_goal": "推进飞控调试"}))
    with pytest.raises(CASConflictError):
        store1.compare_and_swap_workspace(ws_b.model_copy(update={"current_goal": "并发旧写"}))

    def worker(_: int) -> None:
        store1.mutate_workspace_with_retry(
            "s_cas",
            lambda w: w.model_copy(update={"ignition_count": w.ignition_count + 1}),
            max_retries=20,
            base_backoff_sec=0.001,
        )

    with ThreadPoolExecutor(max_workers=4) as pool:
        list(pool.map(worker, range(40)))

    item = PendingBgItem(
        record_id="rec_old_01",
        content="三天前提到IMU零偏需要温补",
        score=0.71,
        source_goal="推进飞控调试",
        enqueued_at=clock.now(),
    )
    store1.mutate_workspace_with_retry(
        "s_cas",
        lambda w: w.model_copy(update={"pending_bg_queue": [*w.pending_bg_queue, item]}),
    )

    # 模拟进程重启，传入不同的 seed_goal 确认不覆盖持久化状态
    store2 = GNWStore(db_file, clock=clock)
    restored = store2.get_or_create_workspace("s_cas", seed_goal="不应覆盖的默认目标")
    assert restored.current_goal == "推进飞控调试"
    assert restored.ignition_count == 40
    assert restored.version == 43  # 1(init) + 1(goal) + 40(threads) + 1(queue)
    assert len(restored.pending_bg_queue) == 1
    assert restored.pending_bg_queue[0].record_id == "rec_old_01"


def test_fts5_trigram_partial_overlap_and_json_safe_like_and_tombstone(store: GNWStore, clock: VirtualClock) -> None:
    """
    验证自查修复后的检索可靠性：
    1. FTS5 trigram 支持部分重合查询（如“周五提交英语作文代码”召回“周五提交电赛飞控代码”）；
    2. 1-2 字短查询不被 JSON 符号（[ " ,）或 LIKE 通配符（% _）污染；
    3. 失活记录从 FTS5 剔除，重新激活时可恢复检索。
    """
    sid = "s_lex"
    rec1 = store.insert_record(
        Record(
            session_id=sid,
            kind=RecordKind.FACT,
            content="家里养了一只橘猫",
            keywords=["宠物"],
            last_accessed_at=clock.now(),
            created_at=clock.now(),
        )
    )
    rec2 = store.insert_record(
        Record(
            session_id=sid,
            kind=RecordKind.FACT,
            content="周五提交电赛飞控代码",
            keywords=["截止日期"],
            last_accessed_at=clock.now(),
            created_at=clock.now(),
        )
    )

    # 部分重合三元组召回（修复原整句短语匹配缺陷）
    hits_partial = store.prefilter_memories_lexical(sid, "周五提交英语作文代码")
    assert [r.id for r in hits_partial] == [rec2.id]

    # 单字包含查询命中正文与关键词
    assert [r.id for r in store.prefilter_memories_lexical(sid, "猫")] == [rec1.id]
    assert [r.id for r in store.prefilter_memories_lexical(sid, "宠物")] == [rec1.id]

    # 注入防御：通配符与 JSON 语法字符不得误命中
    for bad in ("%", "_", "[", '"', ","):
        assert store.prefilter_memories_lexical(sid, bad) == []

    # 失活剔除与双向状态同步
    assert store.update_record_status(sid, rec1.id, RecordStatus.SUPERSEDED) is True
    assert store.prefilter_memories_lexical(sid, "猫") == []
    assert store.update_record_status(sid, rec1.id, RecordStatus.ACTIVE) is True
    assert [r.id for r in store.prefilter_memories_lexical(sid, "猫")] == [rec1.id]


def test_alarm_batch_persistence_and_model_invariants(tmp_path: Path, clock: VirtualClock) -> None:
    """验证闹钟批量局部记账重启持久性、NaN 拦截、队列排序键及槽位硬上限。"""
    db_file = tmp_path / "alarm.db"
    store1 = GNWStore(db_file, clock=clock)
    sid = "s_alarm"
    due = clock.now() + 3600

    tasks = [
        store1.insert_record(
            Record(
                session_id=sid,
                kind=RecordKind.TASK,
                content=f"任务{i}",
                importance=0.9 - i * 0.1,
                due_at=due,
                last_accessed_at=clock.now(),
                created_at=clock.now() + i,
            )
        )
        for i in range(5)
    ]

    # 仅给前 3 个上桌任务记账，落选 2 个保持未提醒
    updated = store1.record_alarm_reminders(sid, [t.id for t in tasks[:3]])
    assert len(updated) == 3

    # 重启后校验退避次数持久不归零
    store2 = GNWStore(db_file, clock=clock)
    for t in tasks[:3]:
        r = store2.get_record(t.id)
        assert r is not None and r.reminder_count == 1 and r.is_alarm_in_cooldown(clock.now()) is True
    for t in tasks[3:]:
        r = store2.get_record(t.id)
        assert r is not None and r.reminder_count == 0 and r.is_alarm_in_cooldown(clock.now()) is False

    # 禁止 :memory:
    with pytest.raises(ValueError):
        GNWStore(":memory:", clock=clock)

    # 禁止 NaN 污染
    with pytest.raises(ValidationError):
        Record(
            session_id=sid,
            kind=RecordKind.FACT,
            content="坏数据",
            importance=float("nan"),
            last_accessed_at=clock.now(),
            created_at=clock.now(),
        )

    # 槽位上限 <= 3 强校验
    with pytest.raises(ValidationError):
        Workspace(
            session_id=sid,
            active_slots=[
                WorkspaceSlot(record_id=f"r{i}", kind=RecordKind.FACT, content="x", score=0.5)
                for i in range(4)
            ],
        )

    # 队列丢弃审计落盘
    discard = store2.log_queue_discard(
        sid,
        PendingBgItem(record_id=tasks[0].id, content="任务0", score=0.7, source_goal="目标", enqueued_at=clock.now()),
        DiscardReason.EXPIRED_24H,
    )
    assert discard.meta["discard_reason"] == "expired_24h"


# ----------------------------------------------------------------------
# 本轮审阅新增回归门禁：三处实测实锤漏洞的最小复现与修复锁定
# ----------------------------------------------------------------------


def test_regression_fts_index_query_symmetric_cleaning(store: GNWStore, clock: VirtualClock) -> None:
    """漏洞 1：FTS 索引体未清洗而查询已清洗，停用词两侧不对称导致粗筛漏召回。
    mem='睡觉的地方' query='睡觉地方'：冻结 R=1.0，修复前 FTS hits=0。"""
    rec = store.insert_record(
        Record(
            session_id="s_sym",
            kind=RecordKind.FACT,
            content="睡觉的地方",
            last_accessed_at=clock.now(),
            created_at=clock.now(),
        )
    )
    hits = store.prefilter_memories_lexical("s_sym", "睡觉地方")
    assert [r.id for r in hits] == [rec.id]


def test_regression_nan_inf_meta_rejected_at_boundary(clock: VirtualClock) -> None:
    """漏洞 2：meta 为 dict[str, Any]，allow_inf_nan 管不到内部浮点。
    NaN 会击穿冷却比较（now < NaN 恒 False）并落盘非法 JSON。须在模型边界递归拒绝。"""
    for bad_val in (float("nan"), float("inf"), float("-inf")):
        with pytest.raises(ValidationError):
            Record(
                session_id="s_nan",
                kind=RecordKind.FACT,
                content="坏 meta",
                last_accessed_at=clock.now(),
                created_at=clock.now(),
                meta={"bg_surface_count": 1, "last_surfaced_at": bad_val},
            )
    # 嵌套结构同样拦截
    with pytest.raises(ValidationError):
        Record(
            session_id="s_nan",
            kind=RecordKind.FACT,
            content="嵌套坏 meta",
            last_accessed_at=clock.now(),
            created_at=clock.now(),
            meta={"nested": {"deep": [float("nan")]}},
        )


def test_regression_short_query_stopword_adjacency(store: GNWStore, clock: VirtualClock) -> None:
    """漏洞 3：短查询 LIKE 对原文匹配，清洗剔除停用词会创造新邻接。
    mem='睡了觉' query='睡觉'：冻结 R=1.0，修复前原文 LIKE 漏召回。"""
    rec = store.insert_record(
        Record(
            session_id="s_adj",
            kind=RecordKind.FACT,
            content="睡了觉",
            last_accessed_at=clock.now(),
            created_at=clock.now(),
        )
    )
    hits = store.prefilter_memories_lexical("s_adj", "睡觉")
    assert [r.id for r in hits] == [rec.id]
    # 注入防御在对称包含路径下仍然成立（清洗后注入字符必为空）
    for bad in ("%", "_", "[", '"', ","):
        assert store.prefilter_memories_lexical("s_adj", bad) == []