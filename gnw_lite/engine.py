from __future__ import annotations

from dataclasses import dataclass, field
from datetime import tzinfo

from gnw_lite.attention import (
    BG_TOPIC_COOLDOWN_SIM,
    MMR_VECTOR_SIM_LIMIT,
    AttentionEngine,
    compute_context_novelty,
    cosine_similarity,
    is_bg_ineligible_fact,
    is_in_bg_topic_cooldown,
)
from gnw_lite.llm import (
    DEFAULT_SEED_GOAL,
    SYSTEM_PERSONA_V153,
    BaseLLMAdapter,
    BroadcastContext,
    LLMCallResult,
    WorkspaceParseError,
    parse_workspace_response,
    sanitize_fallback_reply,
)
from gnw_lite.models import (
    DialogueRole,
    DiscardReason,
    PendingBgItem,
    Record,
    RecordKind,
    RecordStatus,
    TrackType,
    Workspace,
    WorkspaceSlot,
    WorkspaceUpdateProposal,
    has_negation_marker,
    local_calendar_date,
)
from gnw_lite.store import GNWStore

MAX_CAUSAL_DEPTH: int = 2
MAX_BG_QUEUE_SIZE: int = 5
BG_QUEUE_TTL_SECONDS: float = 24.0 * 3600.0
BG_PACE_SECONDS: float = 30.0 * 60.0
BG_DAILY_BUDGET: int = 8
DESKTOP_BG_PACE_SECONDS: float = 150.0 * 60.0
DESKTOP_BG_DAILY_BUDGET: int = 4
AUTO_TRACK_DIALOGUE_MAX_AGE_SECONDS: float = 2.0 * 3600.0
ALARM_HORIZON_HOURS: float = 2.0
MAX_ALARM_BATCH: int = 3
# v1.5.3 写入门禁：importance 低于此线的 fact 提案直接丢弃（挡当天通勤/天气吐槽等流水账）
FACT_MIN_IMPORTANCE: float = 0.50

# v1.6.0 Phase B 两级防滚雪球常量
FACT_DEDUPE_WINDOW_SECONDS: float = 24.0 * 3600.0
FACT_DEDUPE_COS_THRESHOLD: float = 0.90
FACT_DEDUPE_MIN_EXTRA_CHARS: int = 4
TASK_DEDUPE_WINDOW_SECONDS: float = 15.0 * 60.0
TASK_DEDUPE_COS_THRESHOLD: float = 0.82
TASK_DEDUPE_DUE_DELTA_SECONDS: float = 30.0 * 60.0
RECENT_DRAFT_WINDOW_SECONDS: float = 30.0 * 60.0
MAX_RECENT_DRAFTS: int = 3


@dataclass(frozen=True)
class CycleResult:
    ignited: bool
    track: TrackType
    reply: str = ""
    slots: list[WorkspaceSlot] = field(default_factory=list)
    xml_fallback: bool = False
    reason: str = ""


class GNWEngine:
    """
    GNW-Lite v1.5.1 确定性认知主控引擎：
    - 车道一（user_input）：100% 强制点火；仅该轨道有权修改 current_goal；命中记忆刷新热度并保留 24h 冷却地板
    - 车道二（alarm）：截止前 2h 硬契约；同 Tick 最多 3 任务打包 1 次调用并局部记账；4h->8h->16h 退避
    - 车道三（background）：排队黑板持久化、30min 放行 1 条、出队不重验 R_i（顺带想起）、24h<=8 预算、永不刷热度
    - 网络调用期间严禁持有 SQLite 写事务
    """

    def __init__(
        self,
        store: GNWStore,
        llm: BaseLLMAdapter,
        *,
        attention: AttentionEngine | None = None,
        persona: str = SYSTEM_PERSONA_V153,
        default_seed_goal: str = DEFAULT_SEED_GOAL,
        bg_pace_seconds: float = BG_PACE_SECONDS,
        bg_daily_budget: int = BG_DAILY_BUDGET,
        bg_topic_cooldown_sim: float = BG_TOPIC_COOLDOWN_SIM,
        local_tz: tzinfo | None = None,
        enable_write_dedupe: bool = True,
        enable_recent_drafts: bool = True,
        enable_vector_mmr: bool = True,
        enable_discrete_importance: bool = True,
        vector_mmr_limit: float = MMR_VECTOR_SIM_LIMIT,
    ) -> None:
        self.store = store
        self.llm = llm
        self.attention = attention or AttentionEngine()
        self.persona = persona
        self.default_seed_goal = default_seed_goal
        self.bg_pace_seconds = max(0.0, float(bg_pace_seconds))
        self.bg_daily_budget = max(0, int(bg_daily_budget))
        self.bg_topic_cooldown_sim = float(bg_topic_cooldown_sim)
        self.local_tz = local_tz
        self.enable_write_dedupe = bool(enable_write_dedupe)
        self.enable_recent_drafts = bool(enable_recent_drafts)
        self.enable_vector_mmr = bool(enable_vector_mmr)
        self.enable_discrete_importance = bool(enable_discrete_importance)
        self.vector_mmr_limit = float(vector_mmr_limit)

    # ------------------------------------------------------------------
    # 对外入口 1：用户交互直通车（Track 1: user_input）
    # ------------------------------------------------------------------

    def handle_user_input(
        self,
        session_id: str,
        user_text: str,
        *,
        causal_depth: int = 0,
        ambient_note: str | None = None,
    ) -> CycleResult:
        now = self.store.clock.now()
        ws = self.store.get_or_create_workspace(session_id, seed_goal=self.default_seed_goal)

        if causal_depth >= MAX_CAUSAL_DEPTH:
            self._write_ignition_log(
                session_id=session_id,
                track=TrackType.USER_INPUT,
                ignited=False,
                now_epoch=now,
                extra_meta={"reason": "causal_depth_limit", "causal_depth": causal_depth},
            )
            return CycleResult(ignited=False, track=TrackType.USER_INPUT, reason="causal_depth_limit")

        # 1. 落盘用户发言
        self.store.insert_dialogue(
            session_id,
            role=DialogueRole.USER,
            content=user_text,
            track=TrackType.USER_INPUT,
            extra_meta={"causal_depth": causal_depth},
        )

        # 2. 注意力打分与 MMR 挑槽（<= 3）
        scored = self.attention.score_user_candidates(self.store, session_id, user_text, now)
        slots = self.attention.select_user_slots_mmr(
            scored,
            max_slots=3,
            use_vector_mmr=self.enable_vector_mmr,
            vector_sim_limit=self.vector_mmr_limit,
        )
        slot_ids = [s.record_id for s in slots]

        # 2.5 v1.6.0 Phase B 第二级：近期 30 分钟草稿白名单（<=3 条，不占 Top-3 槽位）
        recent_drafts: list[Record] = []
        if self.enable_recent_drafts:
            recent_drafts = self.store.list_recent_active_drafts(
                session_id,
                now,
                within_seconds=RECENT_DRAFT_WINDOW_SECONDS,
                exclude_ids=set(slot_ids),
                limit=MAX_RECENT_DRAFTS,
            )

        # 2.6 v2.0 活跃待办速查索引（不占 Top-3 槽位，专供口头销号/改期查 ID）
        active_tasks_index = [
            rec
            for rec in self.store.list_active_memories(session_id)
            if rec.kind == RecordKind.TASK and rec.id not in set(slot_ids)
        ][:5]

        # 3. 唤醒大模型（无写事务持有）
        ctx = self._build_broadcast_ctx(
            ws=ws,
            track=TrackType.USER_INPUT,
            now_epoch=now,
            slots=slots,
            user_message=user_text,
            recent_drafts=recent_drafts,
            active_tasks_index=active_tasks_index,
            ambient_note=ambient_note,
        )
        llm_res, proposal, reply, xml_fallback = self._invoke_and_parse(ctx)

        # 4. 确定性内核校验与原子提交
        self.store.reset_bg_surface_count_on_user_hit(session_id, slot_ids, now)
        allowed_inv = set(slot_ids) | {d.id for d in recent_drafts}
        invalidated, completed, created_ids = self._apply_state_proposals(
            session_id=session_id,
            proposal=proposal,
            allowed_invalidate_ids=allowed_inv,
            now_epoch=now,
        )
        removed_ids = set(invalidated) | set(completed)

        def _mutate_user_ws(cur: Workspace) -> Workspace:
            new_goal = proposal.goal.strip() if (proposal.goal and proposal.goal.strip()) else cur.current_goal
            new_focus = [f.strip() for f in proposal.next_focus if f and f.strip()] or cur.next_focus
            cleaned_queue = [item for item in cur.pending_bg_queue if item.record_id not in removed_ids]
            return cur.model_copy(
                update={
                    "current_goal": new_goal,
                    "next_focus": new_focus,
                    "active_slots": slots,
                    "pending_bg_queue": cleaned_queue,
                    "ignition_count": cur.ignition_count + 1,
                    "last_ignition_at": now,
                }
            )

        self.store.mutate_workspace_with_retry(session_id, _mutate_user_ws)

        self.store.insert_dialogue(
            session_id,
            role=DialogueRole.ASSISTANT,
            content=reply,
            track=TrackType.USER_INPUT,
        )
        self._write_ignition_log(
            session_id=session_id,
            track=TrackType.USER_INPUT,
            ignited=True,
            now_epoch=now,
            llm_res=llm_res,
            xml_fallback=xml_fallback,
            extra_meta={
                "slot_ids": slot_ids,
                "invalidated_ids": invalidated,
                "completed_task_ids": completed,
                "created_memory_ids": created_ids,
                "causal_depth": causal_depth,
            },
        )
        return CycleResult(
            ignited=True,
            track=TrackType.USER_INPUT,
            reply=reply,
            slots=slots,
            xml_fallback=xml_fallback,
            reason="user_input_forced",
        )

    # ------------------------------------------------------------------
    # 对外入口 2：60s 后台巡检 Tick（仲裁 Track 2 alarm 与 Track 3 background）
    # ------------------------------------------------------------------

    def tick(
        self,
        session_id: str,
        *,
        causal_depth: int = 0,
        ambient_bg_query: str | None = None,
    ) -> CycleResult:
        now = self.store.clock.now()
        ws = self.store.get_or_create_workspace(session_id, seed_goal=self.default_seed_goal)

        if causal_depth >= MAX_CAUSAL_DEPTH:
            self._write_ignition_log(
                session_id=session_id,
                track=TrackType.BACKGROUND,
                ignited=False,
                now_epoch=now,
                extra_meta={"reason": "causal_depth_limit", "causal_depth": causal_depth},
            )
            return CycleResult(ignited=False, track=TrackType.BACKGROUND, reason="causal_depth_limit")

        # 优先扫描车道二（alarm）：契约闹钟优先于后台联想
        due_tasks = self.store.list_due_alarms(session_id, now, horizon_hours=ALARM_HORIZON_HOURS)
        eligible_alarms = [t for t in due_tasks if not t.is_alarm_in_cooldown(now)]
        if eligible_alarms:
            return self._execute_alarm_batch(ws, eligible_alarms[:MAX_ALARM_BATCH], now, causal_depth=causal_depth)

        # 无待播闹钟时执行车道三（background）
        return self._execute_background_cycle(
            ws,
            now,
            causal_depth=causal_depth,
            ambient_bg_query=ambient_bg_query,
        )

    # ------------------------------------------------------------------
    # 车道二：同 Tick 批量闹钟合并与局部记账
    # ------------------------------------------------------------------

    def _execute_alarm_batch(
        self,
        ws: Workspace,
        batch: list[Record],
        now_epoch: float,
        *,
        causal_depth: int,
    ) -> CycleResult:
        session_id = ws.session_id
        slots = [
            WorkspaceSlot(
                record_id=t.id,
                kind=t.kind,
                content=t.content,
                score=1.0,
                due_at=t.due_at,
            )
            for t in batch
        ]
        overdue_wrapup_ids = [t.id for t in batch if t.is_alarm_overdue_24h(now_epoch)]
        ctx = self._build_broadcast_ctx(
            ws=ws,
            track=TrackType.ALARM,
            now_epoch=now_epoch,
            slots=slots,
            overdue_wrapup_ids=overdue_wrapup_ids,
        )
        llm_res, proposal, reply, xml_fallback = self._invoke_and_parse(ctx)

        batch_ids = [t.id for t in batch]
        # 局部记账：仅更新本轮实际进入广播槽位的 <=3 个任务，落选者留待下 Tick 重排
        self.store.record_alarm_reminders(session_id, batch_ids, now_epoch)

        # 非 user_input 轨道严禁修改 current_goal
        invalidated, completed, created_ids = self._apply_state_proposals(
            session_id=session_id,
            proposal=proposal,
            allowed_invalidate_ids=set(batch_ids),
            now_epoch=now_epoch,
        )
        removed_ids = set(invalidated) | set(completed)

        def _mutate_alarm_ws(cur: Workspace) -> Workspace:
            new_focus = [f.strip() for f in proposal.next_focus if f and f.strip()] or cur.next_focus
            cleaned_queue = [item for item in cur.pending_bg_queue if item.record_id not in removed_ids]
            return cur.model_copy(
                update={
                    "next_focus": new_focus,
                    "active_slots": slots,
                    "pending_bg_queue": cleaned_queue,
                    "ignition_count": cur.ignition_count + 1,
                    "last_ignition_at": now_epoch,
                    # 闹钟不消耗 bg_pace，不改写 last_bg_broadcast_at
                }
            )

        self.store.mutate_workspace_with_retry(session_id, _mutate_alarm_ws)

        self.store.insert_dialogue(
            session_id,
            role=DialogueRole.ASSISTANT,
            content=reply,
            track=TrackType.ALARM,
            extra_meta={"alarm_task_ids": batch_ids},
        )
        self._write_ignition_log(
            session_id=session_id,
            track=TrackType.ALARM,
            ignited=True,
            now_epoch=now_epoch,
            llm_res=llm_res,
            xml_fallback=xml_fallback,
            extra_meta={
                "slot_ids": batch_ids,
                "invalidated_ids": invalidated,
                "completed_task_ids": completed,
                "created_memory_ids": created_ids,
                "causal_depth": causal_depth,
            },
        )
        return CycleResult(
            ignited=True,
            track=TrackType.ALARM,
            reply=reply,
            slots=slots,
            xml_fallback=xml_fallback,
            reason="alarm_due_batch",
        )

    # ------------------------------------------------------------------
    # 车道三：后台打捞入队 + 30min 出队（顺带想起）+ 24h<=8 预算控制
    # ------------------------------------------------------------------

    def _execute_background_cycle(
        self,
        ws: Workspace,
        now_epoch: float,
        *,
        causal_depth: int,
        ambient_bg_query: str | None = None,
    ) -> CycleResult:
        session_id = ws.session_id
        window_start = now_epoch - 24.0 * 3600.0
        # v2.0 P0 优化：先查 24h 预算，配额耗尽直接早退（0 向量/精排网络调用）
        daily_count = self.store.count_bg_broadcasts_in_window(session_id, window_start, now_epoch)
        budget_ok = daily_count < self.bg_daily_budget
        if not budget_ok:
            self._write_ignition_log(
                session_id=session_id,
                track=TrackType.BACKGROUND,
                ignited=False,
                now_epoch=now_epoch,
                extra_meta={
                    "reason": "bg_daily_budget_exhausted",
                    "queue_size": len(ws.pending_bg_queue),
                    "daily_bg_count": daily_count,
                    "causal_depth": causal_depth,
                },
            )
            return CycleResult(ignited=False, track=TrackType.BACKGROUND, reason="bg_daily_budget_exhausted")

        recent_surfaced = self.store.list_recent_bg_surfaced_records(session_id, window_start, now_epoch)
        clean_ambient_q = (ambient_bg_query or "").strip()
        if clean_ambient_q:
            bg_query = clean_ambient_q
            bg_source_goal = clean_ambient_q
        elif ws.current_goal.strip() == self.default_seed_goal.strip() and ws.next_focus:
            bg_query = " ".join(ws.next_focus).strip()
            bg_source_goal = ws.current_goal
        else:
            bg_query = f"{ws.current_goal} {' '.join(ws.next_focus)}".strip()
            bg_source_goal = ws.current_goal
        new_items = self.attention.evaluate_background_candidates(
            self.store,
            session_id,
            bg_query,
            source_goal=bg_source_goal,
            now_epoch=now_epoch,
            recent_surfaced=recent_surfaced,
            topic_cooldown_sim=self.bg_topic_cooldown_sim,
        )

        # 1. 合并入队与预清理，确保同分 FIFO tie-break 与容量上限 5
        merged_queue, pre_discards = self._merge_and_prune_queue(
            session_id=session_id,
            existing=ws.pending_bg_queue,
            incoming=new_items,
            now_epoch=now_epoch,
        )
        for item, reason in pre_discards:
            self.store.log_queue_discard(session_id, item, reason)

        # 2. 检查全局节流（24h 预算已在顶部早退核验）
        pace_ok = ws.last_bg_broadcast_at is None or (now_epoch - ws.last_bg_broadcast_at) >= self.bg_pace_seconds

        chosen_item: PendingBgItem | None = None
        chosen_record: Record | None = None
        dequeue_discards: list[tuple[PendingBgItem, DiscardReason]] = []

        if pace_ok and budget_ok and merged_queue:
            novelty_history = self.store.get_novelty_history_texts(session_id, user_turns=6, auto_broadcasts=6)

            remaining_queue: list[PendingBgItem] = []
            for idx, item in enumerate(merged_queue):
                if chosen_item is not None:
                    remaining_queue.append(item)
                    continue
                if (now_epoch - item.enqueued_at) >= BG_QUEUE_TTL_SECONDS:
                    dequeue_discards.append((item, DiscardReason.EXPIRED_24H))
                    continue
                rec = self.store.get_record(item.record_id)
                if rec is None or rec.status != RecordStatus.ACTIVE:
                    dequeue_discards.append((item, DiscardReason.INACTIVE_STATUS))
                    continue
                if is_bg_ineligible_fact(rec):
                    dequeue_discards.append((item, DiscardReason.BG_MUTED))
                    continue
                if rec.is_bg_in_cooldown(now_epoch):
                    dequeue_discards.append((item, DiscardReason.IN_COOLDOWN))
                    continue
                if is_in_bg_topic_cooldown(rec, recent_surfaced, threshold=self.bg_topic_cooldown_sim):
                    dequeue_discards.append((item, DiscardReason.TOPIC_COOLDOWN))
                    continue
                # 出队不重验与最新 current_goal 的 R_i（“顺带想起”语义），但必须复验新颖度 C_i == 1.0
                if compute_context_novelty(rec.content, novelty_history) <= 0.0:
                    dequeue_discards.append((item, DiscardReason.NOT_NOVEL))
                    continue
                chosen_item = item
                chosen_record = rec
            merged_queue = remaining_queue

        for item, reason in dequeue_discards:
            self.store.log_queue_discard(session_id, item, reason)

        # 3. 无论是否出队播报，先原子保存队列更新（调用 LLM 前释放事务）
        def _save_queue_only(cur: Workspace) -> Workspace:
            return cur.model_copy(update={"pending_bg_queue": merged_queue})

        ws_after_queue = self.store.mutate_workspace_with_retry(session_id, _save_queue_only)

        if chosen_item is None or chosen_record is None:
            discard_reasons = {r for _, r in dequeue_discards}
            topic_blocked = (
                DiscardReason.TOPIC_COOLDOWN in discard_reasons
                or getattr(self.attention, "last_bg_topic_cooldown_hits", 0) > 0
            )
            if not budget_ok:
                silent_reason = "bg_daily_budget_exhausted"
            elif not pace_ok and merged_queue:
                silent_reason = "bg_pacing_cooldown"
            elif topic_blocked:
                silent_reason = "bg_topic_cooldown"
            elif not merged_queue:
                silent_reason = "bg_queue_empty"
            else:
                silent_reason = "bg_pacing_cooldown"
            self._write_ignition_log(
                session_id=session_id,
                track=TrackType.BACKGROUND,
                ignited=False,
                now_epoch=now_epoch,
                extra_meta={
                    "reason": silent_reason,
                    "queue_size": len(merged_queue),
                    "daily_bg_count": daily_count,
                    "causal_depth": causal_depth,
                },
            )
            return CycleResult(ignited=False, track=TrackType.BACKGROUND, reason=silent_reason)

        # 4. 出队播报（1 个槽位，附带入队时 source_goal）
        slot = WorkspaceSlot(
            record_id=chosen_record.id,
            kind=chosen_record.kind,
            content=chosen_record.content,
            score=chosen_item.score,
            due_at=chosen_record.due_at,
        )
        ctx = self._build_broadcast_ctx(
            ws=ws_after_queue,
            track=TrackType.BACKGROUND,
            now_epoch=now_epoch,
            slots=[slot],
            bg_source_goal=chosen_item.source_goal,
        )
        llm_res, proposal, reply, xml_fallback = self._invoke_and_parse(ctx)

        # 5. 更新终身习惯化退避计数（绝不触碰 last_accessed_at）
        self.store.record_bg_surface(session_id, chosen_record.id, now_epoch)
        invalidated, completed, created_ids = self._apply_state_proposals(
            session_id=session_id,
            proposal=proposal,
            allowed_invalidate_ids={chosen_record.id},
            now_epoch=now_epoch,
        )
        removed_ids = set(invalidated) | set(completed)

        def _commit_bg_broadcast(cur: Workspace) -> Workspace:
            new_focus = [f.strip() for f in proposal.next_focus if f and f.strip()] or cur.next_focus
            cleaned_queue = [item for item in cur.pending_bg_queue if item.record_id not in removed_ids]
            return cur.model_copy(
                update={
                    "next_focus": new_focus,
                    "active_slots": [slot],
                    "pending_bg_queue": cleaned_queue,
                    "ignition_count": cur.ignition_count + 1,
                    "last_ignition_at": now_epoch,
                    "last_bg_broadcast_at": now_epoch,
                }
            )

        self.store.mutate_workspace_with_retry(session_id, _commit_bg_broadcast)

        self.store.insert_dialogue(
            session_id,
            role=DialogueRole.ASSISTANT,
            content=reply,
            track=TrackType.BACKGROUND,
            extra_meta={"surfaced_record_id": chosen_record.id, "source_goal": chosen_item.source_goal},
        )
        self._write_ignition_log(
            session_id=session_id,
            track=TrackType.BACKGROUND,
            ignited=True,
            now_epoch=now_epoch,
            llm_res=llm_res,
            xml_fallback=xml_fallback,
            extra_meta={
                "slot_ids": [chosen_record.id],
                "source_goal": chosen_item.source_goal,
                "invalidated_ids": invalidated,
                "completed_task_ids": completed,
                "created_memory_ids": created_ids,
                "causal_depth": causal_depth,
            },
        )
        return CycleResult(
            ignited=True,
            track=TrackType.BACKGROUND,
            reply=reply,
            slots=[slot],
            xml_fallback=xml_fallback,
            reason="bg_queue_dequeue",
        )

    # ------------------------------------------------------------------
    # 内部辅助：队列合并排序、XML 解析 1 次重试、状态提案校验与日志落盘
    # ------------------------------------------------------------------

    def _merge_and_prune_queue(
        self,
        *,
        session_id: str,
        existing: list[PendingBgItem],
        incoming: list[PendingBgItem],
        now_epoch: float,
    ) -> tuple[list[PendingBgItem], list[tuple[PendingBgItem, DiscardReason]]]:
        discards: list[tuple[PendingBgItem, DiscardReason]] = []
        by_id: dict[str, PendingBgItem] = {}

        for item in existing:
            if (now_epoch - item.enqueued_at) >= BG_QUEUE_TTL_SECONDS:
                discards.append((item, DiscardReason.EXPIRED_24H))
                continue
            rec = self.store.get_record(item.record_id)
            if rec is None or rec.status != RecordStatus.ACTIVE:
                discards.append((item, DiscardReason.INACTIVE_STATUS))
                continue
            if is_bg_ineligible_fact(rec):
                discards.append((item, DiscardReason.BG_MUTED))
                continue
            if rec.is_bg_in_cooldown(now_epoch):
                discards.append((item, DiscardReason.IN_COOLDOWN))
                continue
            by_id[item.record_id] = item

        for inc in incoming:
            if inc.record_id in by_id:
                old = by_id[inc.record_id]
                # 保留原 enqueued_at（维护 FIFO 序），更新最高分
                by_id[inc.record_id] = old.model_copy(
                    update={
                        "score": max(old.score, inc.score),
                        "source_goal": inc.source_goal or old.source_goal,
                    }
                )
            else:
                by_id[inc.record_id] = inc

        ordered = sorted(by_id.values(), key=lambda x: x.sort_key())
        if len(ordered) > MAX_BG_QUEUE_SIZE:
            for overflow_item in ordered[MAX_BG_QUEUE_SIZE:]:
                discards.append((overflow_item, DiscardReason.QUEUE_OVERFLOW))
            ordered = ordered[:MAX_BG_QUEUE_SIZE]

        return ordered, discards

    def _build_broadcast_ctx(
        self,
        *,
        ws: Workspace,
        track: TrackType,
        now_epoch: float,
        slots: list[WorkspaceSlot],
        user_message: str | None = None,
        bg_source_goal: str | None = None,
        overdue_wrapup_ids: list[str] | None = None,
        recent_drafts: list[Record] | None = None,
        active_tasks_index: list[Record] | None = None,
        ambient_note: str | None = None,
    ) -> BroadcastContext:
        user_dialogues = self.store.get_recent_user_dialogues(ws.session_id, max_turns=6)
        if track in (TrackType.ALARM, TrackType.BACKGROUND) and user_dialogues:
            user_only = [d for d in user_dialogues if d.meta.get("role") == DialogueRole.USER.value]
            last_ref = user_only[-1] if user_only else user_dialogues[-1]
            age_sec = now_epoch - last_ref.created_at
            crossed_day = local_calendar_date(last_ref.created_at, self.local_tz) != local_calendar_date(
                now_epoch, self.local_tz
            )
            if age_sec > AUTO_TRACK_DIALOGUE_MAX_AGE_SECONDS or crossed_day:
                user_dialogues = []

        if track == TrackType.BACKGROUND:
            latest_auto = None
        else:
            latest_auto = self.store.get_latest_autonomous_reminder(ws.session_id, now_epoch, within_hours=24.0)

        return BroadcastContext(
            session_id=ws.session_id,
            track=track,
            now_epoch=now_epoch,
            current_goal=ws.current_goal,
            next_focus=list(ws.next_focus),
            slots=slots,
            user_dialogues=user_dialogues,
            latest_autonomous_reminder=latest_auto,
            user_message=user_message,
            bg_source_goal=bg_source_goal,
            local_tz=self.local_tz,
            overdue_wrapup_ids=list(overdue_wrapup_ids or []),
            recent_drafts=list(recent_drafts or []),
            active_tasks_index=list(active_tasks_index or []),
            use_discrete_importance=self.enable_discrete_importance,
            ambient_note=ambient_note,
        )

    def _invoke_and_parse(
        self,
        ctx: BroadcastContext,
    ) -> tuple[LLMCallResult, WorkspaceUpdateProposal, str, bool]:
        first_res = self.llm.generate(ctx, persona=self.persona)
        try:
            proposal, reply = parse_workspace_response(first_res.raw_response)
            return first_res, proposal, reply, False
        except WorkspaceParseError as err:
            retry_ctx = BroadcastContext(
                session_id=ctx.session_id,
                track=ctx.track,
                now_epoch=ctx.now_epoch,
                current_goal=ctx.current_goal,
                next_focus=ctx.next_focus,
                slots=ctx.slots,
                user_dialogues=ctx.user_dialogues,
                latest_autonomous_reminder=ctx.latest_autonomous_reminder,
                user_message=ctx.user_message,
                bg_source_goal=ctx.bg_source_goal,
                parse_error_feedback=str(err),
                local_tz=ctx.local_tz,
                overdue_wrapup_ids=list(ctx.overdue_wrapup_ids),
                recent_drafts=list(ctx.recent_drafts),
                active_tasks_index=list(ctx.active_tasks_index),
                use_discrete_importance=ctx.use_discrete_importance,
                ambient_note=ctx.ambient_note,
            )
            second_res = self.llm.generate(retry_ctx, persona=self.persona)
            try:
                proposal, reply = parse_workspace_response(second_res.raw_response)
                return second_res, proposal, reply, False
            except WorkspaceParseError:
                return second_res, WorkspaceUpdateProposal(), sanitize_fallback_reply(second_res.raw_response), True

    def _embed_batch_for_write(self, texts: list[str]) -> tuple[list[list[float]], str]:
        """事务外调用当前 scorer 的向量接口批量嵌入（不可用或异常时静默降级返回空，不中断主链路）。"""
        if not texts:
            return [], ""
        scorer = self.attention.scorer
        embed_fn = getattr(scorer, "embed_texts", None)
        if callable(embed_fn):
            try:
                vecs, model_name = embed_fn(texts)
                if len(vecs) == len(texts):
                    return vecs, str(model_name or "unknown")
            except Exception:
                return [], ""
            return [], ""
        embedder = getattr(scorer, "embedder", None)
        if embedder is not None and getattr(embedder, "configured", True):
            try:
                vecs = embedder.embed(texts)
                if len(vecs) == len(texts):
                    return vecs, str(getattr(embedder, "model_name", "unknown"))
            except Exception:
                return [], ""
        return [], ""

    @staticmethod
    def _task_due_matches(due_new: float | None, due_old: float | None) -> bool:
        if due_new is None and due_old is None:
            return True
        if due_new is not None and due_old is not None:
            return abs(due_new - due_old) <= TASK_DEDUPE_DUE_DELTA_SECONDS
        return False

    def _apply_state_proposals(
        self,
        *,
        session_id: str,
        proposal: WorkspaceUpdateProposal,
        allowed_invalidate_ids: set[str],
        now_epoch: float,
    ) -> tuple[list[str], list[str], list[str]]:
        invalidated: list[str] = []
        for rid in dict.fromkeys(proposal.invalidate_ids):
            if rid in allowed_invalidate_ids:
                if self.store.update_record_status(session_id, rid, RecordStatus.SUPERSEDED):
                    invalidated.append(rid)

        # 任务完结放宽至任意 active 任务（允许用户在任务未进 Top3 时口头销号）
        completed: list[str] = []
        for tid in dict.fromkeys(proposal.complete_task_ids):
            rec = self.store.get_record(tid)
            if rec is not None and rec.session_id == session_id and rec.kind == RecordKind.TASK:
                if rec.status == RecordStatus.ACTIVE:
                    if self.store.update_record_status(session_id, tid, RecordStatus.DONE):
                        completed.append(tid)

        # v1.6.0 Phase B 第一级：事务外单次 batch embedding（同时覆盖新提案与近期缺向量的活跃记录）
        eligible_indices: list[int] = []
        for idx, cand in enumerate(proposal.memory_candidates):
            rec_kind = RecordKind.TASK if cand.kind == "task" else RecordKind.FACT
            if rec_kind == RecordKind.FACT and cand.importance < FACT_MIN_IMPORTANCE:
                continue
            eligible_indices.append(idx)

        cand_vectors: dict[int, list[float]] = {}
        embed_model_name = ""
        recent_facts: list[Record] = []
        recent_tasks: list[Record] = []

        if self.enable_write_dedupe and eligible_indices:
            all_active = self.store.list_active_memories(session_id)
            for rec in all_active:
                age = now_epoch - rec.created_at
                if age < 0:
                    continue
                if rec.kind == RecordKind.FACT and age <= FACT_DEDUPE_WINDOW_SECONDS:
                    recent_facts.append(rec)
                elif rec.kind == RecordKind.TASK and age <= TASK_DEDUPE_WINDOW_SECONDS:
                    recent_tasks.append(rec)

            missing_existing: list[Record] = []
            for rec in (*recent_facts, *recent_tasks):
                vec = rec.meta.get("embedding")
                if not isinstance(vec, list) or not vec:
                    missing_existing.append(rec)

            batch_texts = [proposal.memory_candidates[i].content.strip() for i in eligible_indices] + [
                r.content for r in missing_existing
            ]
            batch_vecs, embed_model_name = self._embed_batch_for_write(batch_texts)
            if len(batch_vecs) == len(batch_texts):
                n_cand = len(eligible_indices)
                for pos, cand_idx in enumerate(eligible_indices):
                    cand_vectors[cand_idx] = batch_vecs[pos]
                for offset, rec in enumerate(missing_existing):
                    vec = batch_vecs[n_cand + offset]
                    self.store.cache_record_embedding(session_id, rec.id, vec, embed_model_name)
                    rec.meta["embedding"] = vec
                    rec.meta["embed_model"] = embed_model_name
                    rec.meta["embedding_at"] = now_epoch

        created_ids: list[str] = []
        for idx, cand in enumerate(proposal.memory_candidates):
            rec_kind = RecordKind.TASK if cand.kind == "task" else RecordKind.FACT
            cand_text = cand.content.strip()
            # v1.5.3 写入门禁：fact 且 importance < 0.50 直接拦截（挡闲聊流水账），
            # 不建记忆、不参与后续检索；只留一条审计日志供复盘。
            if rec_kind == RecordKind.FACT and cand.importance < FACT_MIN_IMPORTANCE:
                self._write_write_guard_log(
                    session_id=session_id,
                    now_epoch=now_epoch,
                    reason="fact_low_importance",
                    content=cand_text,
                    importance=cand.importance,
                )
                continue

            due_at = cand.due_at
            if rec_kind == RecordKind.TASK and cand.due_in_minutes is not None:
                # 相对分钟优先：确定性换算，不依赖模型给绝对时间
                due_at = now_epoch + float(cand.due_in_minutes) * 60.0

            cand_vec = cand_vectors.get(idx)
            skip_insert = False

            if self.enable_write_dedupe and cand_vec:
                if rec_kind == RecordKind.FACT:
                    best_old: Record | None = None
                    best_sim = -1.0
                    for old_rec in recent_facts:
                        old_vec = old_rec.meta.get("embedding")
                        if not isinstance(old_vec, list) or len(old_vec) != len(cand_vec):
                            continue
                        sim = cosine_similarity(cand_vec, old_vec)
                        if sim >= FACT_DEDUPE_COS_THRESHOLD and sim > best_sim:
                            best_sim = sim
                            best_old = old_rec
                    if best_old is not None:
                        extra_chars = len(cand_text) - len(best_old.content.strip())
                        is_neg_override = has_negation_marker(cand_text) and (
                            cand_text != best_old.content.strip()
                        )
                        if extra_chars >= FACT_DEDUPE_MIN_EXTRA_CHARS or is_neg_override:
                            if self.store.update_record_status(session_id, best_old.id, RecordStatus.SUPERSEDED):
                                invalidated.append(best_old.id)
                                recent_facts = [r for r in recent_facts if r.id != best_old.id]
                            guard_reason = (
                                "fact_near_duplicate_negation_supersede"
                                if (is_neg_override and extra_chars < FACT_DEDUPE_MIN_EXTRA_CHARS)
                                else "fact_near_duplicate_supersede"
                            )
                            self._write_write_guard_log(
                                session_id=session_id,
                                now_epoch=now_epoch,
                                reason=guard_reason,
                                content=cand_text,
                                importance=cand.importance,
                            )
                        else:
                            skip_insert = True
                            self._write_write_guard_log(
                                session_id=session_id,
                                now_epoch=now_epoch,
                                reason="fact_near_duplicate_skip",
                                content=cand_text,
                                importance=cand.importance,
                            )
                elif rec_kind == RecordKind.TASK:
                    best_old_task: Record | None = None
                    best_sim = -1.0
                    for old_task in recent_tasks:
                        old_vec = old_task.meta.get("embedding")
                        if not isinstance(old_vec, list) or len(old_vec) != len(cand_vec):
                            continue
                        if not self._task_due_matches(due_at, old_task.due_at):
                            continue
                        sim = cosine_similarity(cand_vec, old_vec)
                        if sim >= TASK_DEDUPE_COS_THRESHOLD and sim > best_sim:
                            best_sim = sim
                            best_old_task = old_task
                    if best_old_task is not None:
                        if self.store.update_record_status(session_id, best_old_task.id, RecordStatus.SUPERSEDED):
                            invalidated.append(best_old_task.id)
                            recent_tasks = [r for r in recent_tasks if r.id != best_old_task.id]
                        self._write_write_guard_log(
                            session_id=session_id,
                            now_epoch=now_epoch,
                            reason="task_short_window_supersede",
                            content=cand_text,
                            importance=cand.importance,
                        )

            if skip_insert:
                continue

            rec_meta: dict[str, object] = {}
            if cand_vec:
                rec_meta = {
                    "embedding": cand_vec,
                    "embed_model": embed_model_name or "unknown",
                    "embedding_at": now_epoch,
                }
            new_rec = self.store.insert_record(
                Record(
                    session_id=session_id,
                    kind=rec_kind,
                    status=RecordStatus.ACTIVE,
                    content=cand_text,
                    keywords=cand.keywords,
                    importance=cand.importance,
                    due_at=due_at,
                    last_accessed_at=now_epoch,
                    meta=rec_meta,
                    created_at=now_epoch,
                )
            )
            created_ids.append(new_rec.id)
            if self.enable_write_dedupe and cand_vec:
                if rec_kind == RecordKind.FACT:
                    recent_facts.append(new_rec)
                else:
                    recent_tasks.append(new_rec)

        return invalidated, completed, created_ids

    def _write_write_guard_log(
        self,
        *,
        session_id: str,
        now_epoch: float,
        reason: str,
        content: str,
        importance: float,
    ) -> None:
        self.store.insert_record(
            Record(
                session_id=session_id,
                kind=RecordKind.IGNITION_LOG,
                status=RecordStatus.ACTIVE,
                content=f"write_guard:{reason}",
                importance=0.0,
                last_accessed_at=now_epoch,
                created_at=now_epoch,
                meta={
                    "track": "write_guard",
                    "reason": reason,
                    "blocked_content": content,
                    "blocked_importance": importance,
                    "floor": FACT_MIN_IMPORTANCE,
                },
            )
        )

    def _write_ignition_log(
        self,
        *,
        session_id: str,
        track: TrackType,
        ignited: bool,
        now_epoch: float,
        llm_res: LLMCallResult | None = None,
        xml_fallback: bool = False,
        extra_meta: dict[str, object] | None = None,
    ) -> Record:
        meta: dict[str, object] = {
            "track": track.value,
            "ignited": ignited,
            "xml_fallback": xml_fallback,
            "model_name": llm_res.model_name if llm_res else None,
            "temperature": llm_res.temperature if llm_res else None,
        }
        if extra_meta:
            meta.update(extra_meta)
        return self.store.insert_record(
            Record(
                session_id=session_id,
                kind=RecordKind.IGNITION_LOG,
                status=RecordStatus.ACTIVE,
                content=f"{track.value}:{'ignited' if ignited else 'idle'}",
                importance=0.0,
                last_accessed_at=now_epoch,
                raw_prompt=llm_res.raw_prompt if llm_res else None,
                raw_response=llm_res.raw_response if llm_res else None,
                meta=meta,
                created_at=now_epoch,
            )
        )