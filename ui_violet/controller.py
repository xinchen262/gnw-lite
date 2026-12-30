"""「薇尔莉特 · 自动手记书房」异步控制器（单 QThread + 只读审计采集，不 import UI 控件）。"""
from __future__ import annotations

import json
import os
import queue
import sqlite3
import threading
import time
import traceback
from collections import Counter
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any

import httpx
from PySide6.QtCore import QObject, QThread, QTimer, Signal

from gnw_lite.attention import (
    USER_SIM_FLOOR,
    AttentionEngine,
    RelevanceScorer,
    RerankEmbeddingScorer,
    resolve_scorer,
)
from gnw_lite.engine import (
    DESKTOP_BG_DAILY_BUDGET,
    DESKTOP_BG_PACE_SECONDS,
    GNWEngine,
)
from gnw_lite.llm import (
    DEFAULT_SEED_GOAL,
    SYSTEM_PERSONA_V153,
    BaseLLMAdapter,
    BroadcastContext,
    LLMCallResult,
    OpenAICompatAdapter,
    ScriptedMockAdapter,
    build_broadcast_prompt,
    parse_workspace_response,
)
from gnw_lite.models import RecordStatus, SystemClock, TrackType
from gnw_lite.store import GNWStore
from ui_violet.media_store import encode_image_for_llm, resolve_attachment, strip_for_storage
from ui_violet.mock_script import seed_demo, violet_mock_handler
from ui_violet.obs_logger import ObsLogger, scrub_sensitive
from ui_violet.theme import MAX_DISPLAY

_STOP = "__stop__"


@dataclass
class StudyTurn:
    """单轮交互或后台巡检的结构化结果。"""

    kind: str  # chat | tick | goal | canary
    track: str = ""  # user_input | alarm | background | ""
    reply: str = ""
    ignited: bool = False
    slots: list[dict[str, Any]] = field(default_factory=list)
    xml_fallback: bool = False
    reason: str = ""
    error: str = ""
    msg_state: str = ""
    struck: list[dict[str, str]] = field(default_factory=list)
    completed: list[dict[str, str]] = field(default_factory=list)
    blocked: list[dict[str, Any]] = field(default_factory=list)
    due_audit: list[dict[str, Any]] = field(default_factory=list)
    alarm_task_ids: list[str] = field(default_factory=list)
    ts: float = 0.0
    latency_ms: float = 0.0


def map_message_state(turn: StudyTurn) -> str:
    """将内核结果映射为前台四态消息标识（空串表示静默）。"""
    if turn.error:
        return "note"
    if not turn.ignited:
        return ""
    if turn.track == "user_input":
        return "reply"
    if turn.track == "alarm":
        return "alarm"
    if turn.track == "background":
        return "recall"
    return ""


def map_history_state(row: dict[str, Any]) -> str:
    """将历史对话行映射为消息组件状态。"""
    if row.get("role") == "user":
        return "user"
    track = str(row.get("track") or "user_input")
    return {
        "user_input": "reply",
        "alarm": "alarm",
        "background": "recall",
    }.get(track, "reply")


class ScorerSpy:
    """非侵入式只读观察器：仅拦截并记录原始相关性分数，绝不改动返回值或参数。"""

    def __init__(self, scorer: RelevanceScorer) -> None:
        self.scorer = scorer
        self.capture: bool = False
        self.last_user: dict[str, float] = {}
        self.last_bg: dict[str, float] = {}
        self._install()

    def _install(self) -> None:
        orig_retrieve = self.scorer.retrieve_and_score_relevance
        spy = self

        def _wrapped_retrieve(store, session_id, query, *, limit=30, **kwargs):
            res = orig_retrieve(store, session_id, query, limit=limit, **kwargs)
            if spy.capture and kwargs.get("floor") is None:
                spy.last_user = {rec.id: float(rel) for rec, rel in res}
            return res

        self.scorer.retrieve_and_score_relevance = _wrapped_retrieve  # type: ignore[method-assign]

        if hasattr(self.scorer, "score_background"):
            orig_bg = self.scorer.score_background

            def _wrapped_bg(store, session_id, query):
                res = orig_bg(store, session_id, query)
                if spy.capture:
                    spy.last_bg = {rec.id: float(rel) for rec, rel in res}
                return res

            self.scorer.score_background = _wrapped_bg  # type: ignore[method-assign]

    def reset_turn(self) -> None:
        self.last_user = {}
        self.last_bg = {}


def _sanitize_summary_30(text: str) -> str:
    """生成脱敏且单行的前 30 字摘要（供 tick 遥测落盘）。"""
    clean = " ".join(str(scrub_sensitive(text or "")).split())
    if len(clean) > 30:
        return clean[:30] + "…"
    return clean


def _open_ro(db_path: Path) -> sqlite3.Connection:
    conn = sqlite3.connect(f"file:{db_path.as_posix()}?mode=ro", uri=True)
    conn.row_factory = sqlite3.Row
    conn.text_factory = lambda b: b.decode("utf-8", errors="replace")
    return conn


def _compose_engine_message(
    raw_text: str,
    quote: dict[str, Any] | None,
    attachments: list[dict[str, Any]],
) -> str:
    """将正文、引用与图片标注拼成传给内核的纯文本（不改变内核检索与提示词接口）。"""
    parts: list[str] = []
    if quote and str(quote.get("text") or "").strip():
        sender = str(quote.get("sender") or "对方").strip()
        q_text = " ".join(str(quote.get("text")).split())
        if len(q_text) > 160:
            q_text = q_text[:159] + "…"
        parts.append(f"[引用「{sender}」的话：“{q_text}”]")

    body = raw_text.strip()
    if body:
        parts.append(body)

    if attachments:
        names = "、".join(str(a.get("name") or "图片") for a in attachments)
        if body:
            parts.append(f"[附带图片：{names}]")
        else:
            parts.append(f"[发送了 {len(attachments)} 张图片：{names}]")

    return "\n".join(parts) if parts else raw_text


def _read_history_ro(db_path: Path, session: str, limit: int = MAX_DISPLAY) -> list[dict[str, Any]]:
    if not db_path.exists():
        return []
    conn = _open_ro(db_path)
    try:
        rows = conn.execute(
            """
            SELECT content, meta_json, created_at
            FROM records
            WHERE session_id = ? AND kind = 'dialogue'
            ORDER BY created_at DESC, rowid DESC
            LIMIT ?
            """,
            (session, limit),
        ).fetchall()
    finally:
        conn.close()

    out: list[dict[str, Any]] = []
    for row in reversed(rows):
        try:
            meta = json.loads(row["meta_json"] or "{}")
        except Exception:
            meta = {}
        display_text = meta.get("display_text")
        shown_content = row["content"] if display_text is None else str(display_text)
        raw_atts = meta.get("attachments") or []
        atts = [resolve_attachment(db_path, a) for a in raw_atts if isinstance(a, dict)]
        raw_quote = meta.get("quote")
        quote = dict(raw_quote) if isinstance(raw_quote, dict) and raw_quote.get("text") else None
        out.append(
            {
                "role": meta.get("role", "assistant"),
                "track": meta.get("track", "user_input"),
                "content": shown_content,
                "ts": row["created_at"],
                "alarm_task_ids": list(meta.get("alarm_task_ids") or []),
                "quote": quote,
                "attachments": atts,
            }
        )
    return out


class StudyMultimodalAdapter(OpenAICompatAdapter):
    """支持原生多模态直传的书房模型适配器（继承 OpenAICompatAdapter，内核零改动）。

    - 纯文本轮次与 alarm/background 轨道原样走父类纯文本请求；
    - 带图片的 user_input 轮次自动编码为 OpenAI 标准 `image_url` data URL 数组发送，
      且绝不把 base64 写进 raw_prompt / SQLite / 观测日志。
    """

    def __init__(self, **kwargs: Any) -> None:
        super().__init__(**kwargs)
        self._pending_image_paths: list[str] = []

    def set_turn_images(self, paths: list[str]) -> None:
        self._pending_image_paths = [str(p) for p in paths if p]

    def clear_turn_images(self) -> None:
        self._pending_image_paths = []

    def generate(
        self,
        ctx: BroadcastContext,
        *,
        persona: str = SYSTEM_PERSONA_V153,
    ) -> LLMCallResult:
        if ctx.track != TrackType.USER_INPUT or not self._pending_image_paths:
            return super().generate(ctx, persona=persona)

        if not self.api_key:
            raise RuntimeError("未配置 GNW_LLM_API_KEY，无法调用 StudyMultimodalAdapter")

        data_urls: list[str] = []
        for path in self._pending_image_paths:
            encoded = encode_image_for_llm(path)
            if encoded:
                data_urls.append(encoded)
        if not data_urls:
            return super().generate(ctx, persona=persona)

        sys_p, usr_p = build_broadcast_prompt(ctx, persona=persona)
        full_prompt = f"[SYSTEM]\n{sys_p}\n\n[USER + {len(data_urls)} image(s)]\n{usr_p}"
        user_content: list[dict[str, Any]] = [{"type": "text", "text": usr_p}]
        for url in data_urls:
            user_content.append({"type": "image_url", "image_url": {"url": url}})

        payload: dict[str, Any] = {
            "model": self.model_name,
            "temperature": self.temperature,
            "messages": [
                {"role": "system", "content": sys_p},
                {"role": "user", "content": user_content},
            ],
        }
        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
        }
        with httpx.Client(timeout=max(float(self.timeout_sec), 60.0)) as client:
            resp = client.post(f"{self.base_url}/chat/completions", headers=headers, json=payload)
            resp.raise_for_status()
            data = resp.json()

        raw_resp = str(data["choices"][0]["message"]["content"])
        return LLMCallResult(
            raw_prompt=full_prompt,
            raw_response=raw_resp,
            model_name=self.model_name,
            temperature=self.temperature,
        )


class _StudyWorker(QObject):
    """运行在独立 QThread 的串行工作对象。"""

    turn_ready = Signal(object)
    snapshot_ready = Signal(object)
    busy_changed = Signal(bool)
    canary_ready = Signal(object)
    status_ready = Signal(str, bool)
    failed = Signal(str)

    def __init__(
        self,
        cfg: dict[str, Any],
        obs: ObsLogger,
        adapter: BaseLLMAdapter | None = None,
        deferred_ids: set[str] | None = None,
        state_lock: threading.Lock | None = None,
    ) -> None:
        super().__init__()
        self.cfg = dict(cfg)
        self.obs = obs
        self._injected_adapter = adapter
        self._deferred_ids = deferred_ids if deferred_ids is not None else set()
        self._state_lock = state_lock or threading.Lock()
        self._q: queue.Queue[tuple[Any, ...]] = queue.Queue()
        self._running = True
        self._tick_queued = False

        self.db_path = Path(self.cfg["db"])
        self.session = str(self.cfg.get("session", "default"))
        self.store: GNWStore | None = None
        self.engine: GNWEngine | None = None
        self.scorer: RelevanceScorer | None = None
        self._spy: ScorerSpy | None = None
        self._effective_scorer = "lexical"

        self._canary_info: dict[str, Any] = {"state": "off", "ok": None}
        self._last_top3: list[dict[str, Any]] = []
        self._blocked_history: list[dict[str, Any]] = []
        self._due_audit_recent: list[dict[str, Any]] = []
        self._silent_reasons: Counter[str] = Counter()
        self._last_error: str = ""

    def _load_today_blocked(self) -> None:
        items: list[dict[str, Any]] = []
        for ev in self.obs.read_day():
            if ev.get("event") == "blocked_fact":
                items.append(
                    {
                        "ts_local": ev.get("ts_local", ""),
                        "content": ev.get("content", ""),
                        "importance": ev.get("importance"),
                        "floor": ev.get("floor", 0.5),
                    }
                )
        self._blocked_history = items[-50:]

    def _boot(self) -> None:
        clock = SystemClock()
        self.store = GNWStore(self.db_path, clock=clock)

        mode = str(self.cfg.get("mode", "openai")).lower()
        if self._injected_adapter is not None:
            adapter: BaseLLMAdapter = self._injected_adapter
        elif mode == "mock":
            adapter = ScriptedMockAdapter(handler=violet_mock_handler)
        else:
            model_name = str(
                self.cfg.get("model") or os.getenv("GNW_LLM_MODEL") or "deepseek-flash"
            )
            adapter = StudyMultimodalAdapter(
                base_url=self.cfg.get("base_url") or None,
                api_key=None,  # 凭证仅允许适配器从环境变量读取
                model_name=model_name,
                temperature=float(self.cfg.get("temperature", 0.3)),
            )

        requested_scorer = "lexical" if mode == "mock" else str(self.cfg.get("scorer", "auto"))
        scorer, effective, banner = resolve_scorer(
            requested_scorer,
            clock=clock,
            min_sim_floor=float(self.cfg.get("embed_floor", USER_SIM_FLOOR)),
        )
        self.scorer = scorer
        self._effective_scorer = effective
        self._spy = ScorerSpy(scorer)

        bg_pace = float(self.cfg.get("bg_pace_seconds", DESKTOP_BG_PACE_SECONDS))
        bg_budget = int(self.cfg.get("bg_daily_budget", DESKTOP_BG_DAILY_BUDGET))
        self.engine = GNWEngine(
            self.store,
            adapter,
            attention=AttentionEngine(scorer=scorer),
            persona=SYSTEM_PERSONA_V153,
            default_seed_goal=DEFAULT_SEED_GOAL,
            bg_pace_seconds=bg_pace,
            bg_daily_budget=bg_budget,
        )
        self.store.get_or_create_workspace(self.session, seed_goal=DEFAULT_SEED_GOAL)

        if mode == "mock" and self.cfg.get("seed_demo", True):
            seed_demo(self.store, self.session)

        self._load_today_blocked()
        self._run_canary_internal()
        self.obs.log(
            "boot",
            mode=mode,
            scorer=self._effective_scorer,
            db_name=self.db_path.name,
            banner=banner,
        )
        status_msg = "书房已就绪"
        if banner:
            status_msg = "未检测到向量凭证，已回退词面匹配"
        self.status_ready.emit(status_msg, True)
        self._emit_snapshot()

    def _run_canary_internal(self) -> dict[str, Any]:
        if isinstance(self.scorer, RerankEmbeddingScorer):
            res = self.scorer.run_canary_probe()
            ok = bool(res.get("ok"))
            payload = {
                "state": "ok" if ok else "fail",
                "ok": ok,
                "positive": res.get("positive"),
                "negative": res.get("negative"),
                "gate": res.get("gate"),
                "neg_ceiling": res.get("neg_ceiling"),
                "model": res.get("model"),
                "reason": res.get("reason", ""),
            }
        else:
            payload = {
                "state": "off",
                "ok": None,
                "reason": "未启用精排校准",
            }
        self._canary_info = payload
        self.canary_ready.emit(dict(payload))
        self.obs.log("canary", **payload)
        return payload

    def loop(self) -> None:
        try:
            self._boot()
        except Exception as exc:
            err_msg = str(scrub_sensitive(f"{type(exc).__name__}: {exc}"))
            tb = str(scrub_sensitive(traceback.format_exc()))
            self._last_error = err_msg
            self.engine = None
            self._canary_info = {"state": "fail", "ok": False, "reason": err_msg}
            self.canary_ready.emit(dict(self._canary_info))
            self.status_ready.emit(f"书房启动未完成：{err_msg}", False)
            self.failed.emit(tb)
            self.obs.log("error", stage="boot", error=err_msg)

        while self._running:
            job = self._q.get()
            kind = job[0]
            if kind == _STOP:
                return
            if kind == "tick" and len(job) == 1:
                with self._state_lock:
                    self._tick_queued = False
            if kind == "snapshot":
                self._emit_snapshot()
                continue
            if self.engine is None or self.store is None:
                turn = StudyTurn(
                    kind=kind,
                    error="书房尚未就绪，请检查凭证与配置",
                    msg_state="note",
                    ts=time.time(),
                )
                self.turn_ready.emit(turn)
                continue

            self.busy_changed.emit(True)
            try:
                self._dispatch(job)
            except Exception as exc:
                err_msg = str(scrub_sensitive(f"{type(exc).__name__}: {exc}"))
                tb = str(scrub_sensitive(traceback.format_exc()))
                self._last_error = err_msg
                turn = StudyTurn(
                    kind=kind,
                    error=err_msg,
                    msg_state="note",
                    ts=time.time(),
                )
                self.turn_ready.emit(turn)
                self.failed.emit(tb)
                self.obs.log("error", stage=kind, error=err_msg)
            finally:
                self.busy_changed.emit(False)
            self._emit_snapshot()

    def _max_rowid(self) -> int:
        if not self.db_path.exists():
            return 0
        conn = _open_ro(self.db_path)
        try:
            row = conn.execute("SELECT COALESCE(MAX(rowid), 0) AS m FROM records").fetchone()
            return int(row["m"]) if row else 0
        finally:
            conn.close()

    def _collect_audit(self, wm: int, turn_now: float) -> dict[str, Any]:
        assert self.store is not None
        blocked: list[dict[str, Any]] = []
        due_audit: list[dict[str, Any]] = []
        struck: list[dict[str, str]] = []
        completed: list[dict[str, str]] = []
        alarm_task_ids: list[str] = []

        if not self.db_path.exists():
            return {
                "blocked": blocked,
                "due_audit": due_audit,
                "struck": struck,
                "completed": completed,
                "alarm_task_ids": alarm_task_ids,
            }

        conn = _open_ro(self.db_path)
        try:
            rows = conn.execute(
                """
                SELECT rowid, id, content, raw_response, meta_json
                FROM records
                WHERE session_id = ? AND kind = 'ignition_log' AND rowid > ?
                ORDER BY rowid ASC
                """,
                (self.session, wm),
            ).fetchall()
        finally:
            conn.close()

        for row in rows:
            try:
                meta = json.loads(row["meta_json"] or "{}")
            except Exception:
                meta = {}
            track = meta.get("track")

            if track == "write_guard":
                blocked.append(
                    {
                        "content": str(meta.get("blocked_content", "")),
                        "importance": meta.get("blocked_importance"),
                        "floor": meta.get("floor", 0.5),
                    }
                )
                continue

            if track in ("user_input", "alarm", "background") and meta.get("ignited"):
                raw_resp = row["raw_response"] or ""
                created_ids = list(meta.get("created_memory_ids") or [])
                created_tasks = []
                for cid in created_ids:
                    rec = self.store.get_record(cid)
                    if rec is not None and rec.kind.value == "task":
                        created_tasks.append(rec)

                try:
                    proposal, _ = parse_workspace_response(raw_resp)
                except Exception:
                    proposal = None

                if proposal is not None:
                    used_indices: set[int] = set()
                    for cand in proposal.memory_candidates:
                        if cand.kind != "task":
                            continue
                        matched_rec = None
                        cand_text = cand.content.strip()
                        for idx, crec in enumerate(created_tasks):
                            if idx not in used_indices and crec.content == cand_text:
                                used_indices.add(idx)
                                matched_rec = crec
                                break
                        kernel_due = matched_rec.due_at if matched_rec else None
                        ref_now = matched_rec.created_at if matched_rec else turn_now
                        delta_min: float | None = None
                        ok: bool | None = None
                        if kernel_due is not None:
                            delta_min = round((kernel_due - ref_now) / 60.0, 2)
                            if cand.due_in_minutes is not None:
                                ok = abs(delta_min - float(cand.due_in_minutes)) < 1.0
                        due_audit.append(
                            {
                                "content": cand_text,
                                "due_in_minutes": cand.due_in_minutes,
                                "due_at_raw": cand.due_at,
                                "kernel_due_at": kernel_due,
                                "delta_min": delta_min,
                                "ok": ok,
                            }
                        )

                for rid in meta.get("invalidated_ids") or []:
                    rec = self.store.get_record(str(rid))
                    struck.append({"id": str(rid), "content": rec.content if rec else str(rid)})

                for tid in meta.get("completed_task_ids") or []:
                    rec = self.store.get_record(str(tid))
                    completed.append({"id": str(tid), "content": rec.content if rec else str(tid)})

                if track == "alarm":
                    alarm_task_ids.extend(str(x) for x in (meta.get("slot_ids") or []))

        return {
            "blocked": blocked,
            "due_audit": due_audit,
            "struck": struck,
            "completed": completed,
            "alarm_task_ids": alarm_task_ids,
        }

    def _enrich_slots(self, raw_slots: list[Any], track: str) -> list[dict[str, Any]]:
        assert self.store is not None
        assert self._spy is not None
        out: list[dict[str, Any]] = []
        for s in raw_slots:
            rec = self.store.get_record(s.record_id)
            if track == "background":
                rel = self._spy.last_bg.get(s.record_id, self._spy.last_user.get(s.record_id))
            else:
                rel = self._spy.last_user.get(s.record_id)
            out.append(
                {
                    "id": s.record_id,
                    "kind": s.kind.value if hasattr(s.kind, "value") else str(s.kind),
                    "content": s.content,
                    "score": float(s.score),
                    "due_at": s.due_at,
                    "rel": round(float(rel), 4) if rel is not None else None,
                    "importance": float(rec.importance) if rec is not None else None,
                }
            )
        return out

    def _attach_dialogue_meta(
        self,
        wm: int,
        *,
        display_text: str,
        quote: dict[str, Any] | None,
        attachments: list[dict[str, Any]],
    ) -> None:
        """旁路把用户消息的引用与图片元数据写入刚落盘的 dialogue 记录，确保重启不丢。"""
        if not self.db_path.exists():
            return
        stored_atts = strip_for_storage(attachments)
        stored_quote = (
            {
                "sender": str(quote.get("sender") or ""),
                "text": str(quote.get("text") or ""),
                "mode": str(quote.get("mode") or "message"),
            }
            if quote and str(quote.get("text") or "").strip()
            else None
        )
        for _ in range(4):
            conn = sqlite3.connect(str(self.db_path), timeout=10.0, isolation_level=None)
            conn.row_factory = sqlite3.Row
            try:
                conn.execute("PRAGMA busy_timeout = 5000;")
                conn.execute("BEGIN IMMEDIATE;")
                row = conn.execute(
                    """
                    SELECT id, meta_json FROM records
                    WHERE session_id = ?
                      AND kind = 'dialogue'
                      AND json_extract(meta_json, '$.role') = 'user'
                      AND rowid > ?
                    ORDER BY rowid ASC
                    LIMIT 1
                    """,
                    (self.session, wm),
                ).fetchone()
                if row is not None:
                    meta = json.loads(row["meta_json"] or "{}")
                    meta["display_text"] = display_text
                    if stored_quote is not None:
                        meta["quote"] = stored_quote
                    if stored_atts:
                        meta["attachments"] = stored_atts
                    conn.execute(
                        "UPDATE records SET meta_json = ? WHERE id = ?",
                        (json.dumps(meta, ensure_ascii=False, allow_nan=False), row["id"]),
                    )
                conn.execute("COMMIT;")
                return
            except sqlite3.OperationalError as exc:
                if conn.in_transaction:
                    conn.execute("ROLLBACK;")
                detail = str(exc).lower()
                if "readonly" in detail or "locked" in detail:
                    continue
                raise
            finally:
                conn.close()

    def _dispatch(self, job: tuple[Any, ...]) -> None:
        assert self.engine is not None and self.store is not None and self._spy is not None
        kind = job[0]

        if kind == "canary":
            info = self._run_canary_internal()
            turn = StudyTurn(
                kind="canary",
                reply="回忆校准已完成。" if info.get("ok") is not False else "回忆校准未通过。",
                ignited=False,
                reason=str(info.get("reason", "")),
                ts=time.time(),
            )
            self.turn_ready.emit(turn)
            return

        if kind == "goal":
            new_goal = str(job[1]).strip()
            self.store.mutate_workspace_with_retry(
                self.session,
                lambda w: w.model_copy(update={"current_goal": new_goal}),
            )
            turn = StudyTurn(
                kind="goal",
                reply=f"案头委办已改定为：{new_goal}",
                ignited=False,
                reason="goal_updated",
                ts=time.time(),
            )
            self.turn_ready.emit(turn)
            return

        if kind == "mark_record":
            record_id = str(job[1]).strip()
            target_status = RecordStatus(str(job[2]))
            ok = self.store.update_record_status(self.session, record_id, target_status)
            if ok:
                self.store.mutate_workspace_with_retry(
                    self.session,
                    lambda w: w.model_copy(
                        update={
                            "pending_bg_queue": [
                                item for item in w.pending_bg_queue if item.record_id != record_id
                            ],
                            "active_slots": [
                                slot for slot in w.active_slots if slot.record_id != record_id
                            ],
                        }
                    ),
                )
                with self._state_lock:
                    self._deferred_ids.discard(record_id)
                self.obs.log(
                    "record_action",
                    action=target_status.value,
                    record_id=record_id,
                )
                msg = "已销号该条待办" if target_status == RecordStatus.DONE else "已划去该条记录"
                self.status_ready.emit(msg, True)
            return

        if kind == "toggle_bg_mute":
            record_id = str(job[1]).strip()
            muted = bool(job[2])
            updated = self.store.set_record_bg_muted(self.session, record_id, muted)
            if updated is not None:
                if muted:
                    self.store.mutate_workspace_with_retry(
                        self.session,
                        lambda w: w.model_copy(
                            update={
                                "pending_bg_queue": [
                                    item for item in w.pending_bg_queue if item.record_id != record_id
                                ]
                            }
                        ),
                    )
                self.obs.log(
                    "record_action",
                    action="bg_mute" if muted else "bg_unmute",
                    record_id=record_id,
                )
                self.status_ready.emit("已设为不再后台提醒" if muted else "已恢复后台提醒", True)
            return

        wm = self._max_rowid()
        turn_now = self.store.clock.now()
        t0 = time.perf_counter()
        self._spy.reset_turn()
        self._spy.capture = True
        raw_chat_text = ""
        chat_quote: dict[str, Any] | None = None
        chat_attachments: list[dict[str, Any]] = []
        try:
            if kind == "chat":
                raw_chat_text = str(job[1])
                chat_quote = job[2] if len(job) > 2 else None
                chat_attachments = list(job[3]) if len(job) > 3 and job[3] else []
                ambient_note = job[4] if len(job) > 4 else None
                engine_text = _compose_engine_message(raw_chat_text, chat_quote, chat_attachments)
                if isinstance(self.engine.llm, StudyMultimodalAdapter):
                    img_paths = [
                        str(a.get("abs_path") or "")
                        for a in chat_attachments
                        if a.get("abs_path")
                    ]
                    self.engine.llm.set_turn_images(img_paths)
                res = self.engine.handle_user_input(
                    self.session,
                    engine_text,
                    ambient_note=ambient_note,
                )
            elif kind == "tick":
                ambient_bg_query = job[1] if len(job) > 1 else None
                res = self.engine.tick(self.session, ambient_bg_query=ambient_bg_query)
            else:
                return
        finally:
            self._spy.capture = False
            if isinstance(self.engine.llm, StudyMultimodalAdapter):
                self.engine.llm.clear_turn_images()

        if kind == "chat" and (chat_quote or chat_attachments):
            self._attach_dialogue_meta(
                wm,
                display_text=raw_chat_text,
                quote=chat_quote,
                attachments=chat_attachments,
            )

        latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        audit = self._collect_audit(wm, turn_now)
        track_val = res.track.value
        slots_dicts = self._enrich_slots(list(res.slots), track_val)

        turn = StudyTurn(
            kind=kind,
            track=track_val,
            reply=res.reply,
            ignited=res.ignited,
            slots=slots_dicts,
            xml_fallback=res.xml_fallback,
            reason=res.reason,
            error="",
            struck=audit["struck"],
            completed=audit["completed"],
            blocked=audit["blocked"],
            due_audit=audit["due_audit"],
            alarm_task_ids=audit["alarm_task_ids"],
            ts=turn_now,
            latency_ms=latency_ms,
        )
        turn.msg_state = map_message_state(turn)

        if kind == "chat" or (res.ignited and slots_dicts):
            self._last_top3 = list(slots_dicts)

        if audit["blocked"]:
            now_str = datetime.now().strftime("%H:%M:%S")
            for b in audit["blocked"]:
                self._blocked_history.append({**b, "ts_local": now_str})
                self.obs.log(
                    "blocked_fact",
                    content=b["content"],
                    importance=b["importance"],
                    floor=b["floor"],
                    turn_kind=kind,
                )
            self._blocked_history = self._blocked_history[-50:]

        if audit["due_audit"]:
            self._due_audit_recent.extend(audit["due_audit"])
            self._due_audit_recent = self._due_audit_recent[-20:]

        if kind == "tick" and not res.ignited:
            reason_key = res.reason or "silent"
            self._silent_reasons[reason_key] += 1
            self.obs.log(
                "tick",
                track=track_val,
                ignited=False,
                reason=reason_key,
                triggered_record_id=None,
                score=None,
                cooldown_reason=reason_key,
                summary_30="",
                latency_ms=latency_ms,
            )
        elif kind == "chat":
            self.obs.log(
                "user_turn",
                track=track_val,
                ignited=res.ignited,
                reason=res.reason,
                xml_fallback=res.xml_fallback,
                slots=[
                    {
                        "id": s["id"],
                        "kind": s["kind"],
                        "rel": s["rel"],
                        "importance": s["importance"],
                        "score": s["score"],
                    }
                    for s in slots_dicts
                ],
                struck_ids=[x["id"] for x in audit["struck"]],
                completed_ids=[x["id"] for x in audit["completed"]],
                blocked_count=len(audit["blocked"]),
                due_audit=audit["due_audit"],
                has_quote=bool(chat_quote),
                attachment_count=len(chat_attachments),
                latency_ms=latency_ms,
            )
        else:
            first_slot = slots_dicts[0] if slots_dicts else None
            triggered_id = first_slot["id"] if first_slot else None
            triggered_score = first_slot["score"] if first_slot else None
            summary_src = (first_slot["content"] if first_slot else "") or res.reply
            self.obs.log(
                "tick",
                track=track_val,
                ignited=True,
                reason=res.reason,
                xml_fallback=res.xml_fallback,
                triggered_record_id=triggered_id,
                score=triggered_score,
                cooldown_reason="",
                summary_30=_sanitize_summary_30(summary_src),
                slot_ids=[s["id"] for s in slots_dicts],
                alarm_task_ids=audit["alarm_task_ids"],
                latency_ms=latency_ms,
            )

        self.turn_ready.emit(turn)

    def _emit_snapshot(self) -> None:
        try:
            self.snapshot_ready.emit(self.collect_snapshot())
        except Exception:
            pass

    def collect_snapshot(self) -> dict[str, Any]:
        assert self.store is not None
        sid = self.session
        now = self.store.clock.now()
        ws = self.store.get_or_create_workspace(sid)
        daily = self.store.count_bg_broadcasts_in_window(sid, now - 24 * 3600, now)

        with self._state_lock:
            deferred_copy = set(self._deferred_ids)

        memories: list[dict[str, Any]] = []
        for m in self.store.list_active_memories(sid):
            memories.append(
                {
                    "id": m.id,
                    "kind": m.kind.value,
                    "status": m.status.value,
                    "content": m.content,
                    "importance": float(m.importance),
                    "due_at": m.due_at,
                    "reminder_count": m.reminder_count,
                    "bg_surface_count": m.bg_surface_count,
                    "cd_bg": m.is_bg_in_cooldown(now),
                    "cd_alarm": m.is_alarm_in_cooldown(now),
                    "bg_muted": m.bg_muted,
                    "overdue_24h": m.is_alarm_overdue_24h(now),
                    "alarm_retired": m.is_alarm_retired(now),
                    "deferred": m.id in deferred_copy,
                }
            )

        logs: list[dict[str, Any]] = []
        if self.db_path.exists():
            conn = _open_ro(self.db_path)
            try:
                rows = conn.execute(
                    """
                    SELECT content, meta_json, created_at
                    FROM records
                    WHERE session_id = ? AND kind = 'ignition_log'
                    ORDER BY rowid DESC
                    LIMIT 40
                    """,
                    (sid,),
                ).fetchall()
            finally:
                conn.close()
            for r in rows:
                try:
                    meta = json.loads(r["meta_json"] or "{}")
                except Exception:
                    meta = {}
                logs.append(
                    {
                        "ts": r["created_at"],
                        "content": r["content"],
                        "track": meta.get("track", ""),
                        "ignited": bool(meta.get("ignited")),
                        "reason": meta.get("reason", ""),
                    }
                )
            logs.reverse()

        audit = {
            "scorer_mode": self._effective_scorer,
            "canary": dict(self._canary_info),
            "rerank_requests": getattr(self.scorer, "rerank_requests", None),
            "rerank_cache_hits": getattr(self.scorer, "rerank_cache_hits", None),
            "rerank_degraded": getattr(self.scorer, "rerank_degraded", None),
            "embed_http_requests": getattr(self.scorer, "http_requests", None),
            "embed_floor_rejects": getattr(self.scorer, "embed_floor_rejects", None),
            "last_top3": list(self._last_top3),
            "blocked": list(self._blocked_history),
            "due_audit_recent": list(self._due_audit_recent),
            "silent_reasons": dict(self._silent_reasons),
            "deferred": sorted(deferred_copy),
            "last_error": self._last_error,
        }

        return {
            "goal": ws.current_goal,
            "next_focus": list(ws.next_focus),
            "slots": [
                {
                    "id": s.record_id,
                    "kind": s.kind.value,
                    "content": s.content,
                    "score": float(s.score),
                    "due_at": s.due_at,
                }
                for s in ws.active_slots
            ],
            "queue": [
                {
                    "id": q.record_id,
                    "content": q.content,
                    "score": float(q.score),
                    "source_goal": q.source_goal,
                }
                for q in ws.pending_bg_queue
            ],
            "ignition_count": ws.ignition_count,
            "version": ws.version,
            "memories": memories,
            "logs": logs,
            "daily_bg": daily,
            "budget": self.engine.bg_daily_budget if self.engine is not None else DESKTOP_BG_DAILY_BUDGET,
            "history": _read_history_ro(self.db_path, sid, limit=MAX_DISPLAY),
            "audit": audit,
        }

    def enqueue(self, job: tuple[Any, ...]) -> None:
        self._q.put(job)

    def stop(self) -> None:
        self._running = False
        self._q.put((_STOP,))


class StudyController(QObject):
    """GUI 线程与内核工作线程的唯一中介（绝不 import 任何 UI 控件）。"""

    turn_ready = Signal(object)
    snapshot_ready = Signal(object)
    busy_changed = Signal(bool)
    chat_pending_changed = Signal(bool)
    canary_ready = Signal(object)
    status_ready = Signal(str, bool)
    failed = Signal(str)

    def __init__(
        self,
        cfg: dict[str, Any],
        adapter: BaseLLMAdapter | None = None,
        obs: ObsLogger | None = None,
        parent: QObject | None = None,
    ) -> None:
        super().__init__(parent)
        self.cfg = dict(cfg)
        self.session = str(self.cfg.get("session", "default"))
        self.db_path = Path(self.cfg["db"])
        self.obs = obs or ObsLogger(session=self.session)
        self._deferred_ids: set[str] = set()
        self._state_lock = threading.Lock()
        self._chat_pending = False

        self.worker = _StudyWorker(
            self.cfg,
            self.obs,
            adapter=adapter,
            deferred_ids=self._deferred_ids,
            state_lock=self._state_lock,
        )
        self.thread = QThread()
        self.worker.moveToThread(self.thread)

        self.thread.started.connect(self.worker.loop)
        self.worker.turn_ready.connect(self._on_worker_turn)
        self.worker.snapshot_ready.connect(self.snapshot_ready)
        self.worker.busy_changed.connect(self.busy_changed)
        self.worker.canary_ready.connect(self.canary_ready)
        self.worker.status_ready.connect(self.status_ready)
        self.worker.failed.connect(self.failed)

        # 定时器必须连到 GUI 线程上的 controller 方法，由它直接 queue.put
        self.tick_timer = QTimer(self)
        interval_sec = max(0, int(self.cfg.get("tick_interval", 60)))
        self._tick_interval_sec = interval_sec
        if interval_sec > 0:
            self.tick_timer.setInterval(interval_sec * 1000)
        self.tick_timer.timeout.connect(self.submit_tick)

    def _on_worker_turn(self, turn: StudyTurn) -> None:
        if getattr(turn, "kind", None) == "chat" and self._chat_pending:
            self._chat_pending = False
            self.chat_pending_changed.emit(False)
        self.turn_ready.emit(turn)

    def start(self) -> None:
        if not self.thread.isRunning():
            self.thread.start()
        if self._tick_interval_sec > 0 and self.cfg.get("tick_enabled", True):
            self.tick_timer.start()

    def shutdown(self) -> None:
        self.tick_timer.stop()
        self.worker.stop()
        self.thread.quit()
        self.thread.wait(3000)

    def submit_chat(
        self,
        text: str,
        *,
        quote: dict[str, Any] | None = None,
        attachments: list[dict[str, Any]] | None = None,
        ambient_note: str | None = None,
    ) -> None:
        clean = text.strip()
        atts = list(attachments or [])
        if not clean and not atts:
            return
        if not self._chat_pending:
            self._chat_pending = True
            self.chat_pending_changed.emit(True)
        q_copy = dict(quote) if quote else None
        note_clean = ambient_note.strip() if isinstance(ambient_note, str) and ambient_note.strip() else None
        self.worker.enqueue(("chat", clean, q_copy, atts, note_clean))

    def submit_tick(self) -> None:
        with self._state_lock:
            if self.worker._tick_queued:
                return
            self.worker._tick_queued = True
        self.worker.enqueue(("tick",))

    def submit_ambient_tick(self, topic_label: str) -> None:
        """由桌面旁观器稳定语境触发的动态轨道三巡检（100% 走既有冷却与门禁护栏）。"""
        clean = str(topic_label or "").strip()
        if not clean:
            return
        self.worker.enqueue(("tick", clean))

    def submit_goal(self, goal: str) -> None:
        clean = goal.strip()
        if not clean:
            return
        self.worker.enqueue(("goal", clean))

    def submit_canary(self) -> None:
        self.worker.enqueue(("canary",))

    def request_snapshot(self) -> None:
        self.worker.enqueue(("snapshot",))

    def mark_record_done(self, record_id: str) -> None:
        rid = str(record_id).strip()
        if rid:
            self.worker.enqueue(("mark_record", rid, RecordStatus.DONE.value))

    def supersede_record(self, record_id: str) -> None:
        rid = str(record_id).strip()
        if rid:
            self.worker.enqueue(("mark_record", rid, RecordStatus.SUPERSEDED.value))

    def set_record_bg_muted(self, record_id: str, muted: bool) -> None:
        rid = str(record_id).strip()
        if rid:
            self.worker.enqueue(("toggle_bg_mute", rid, bool(muted)))

    def confirm_task_done(self, task_ids: list[str], content: str) -> None:
        self.obs.log("alarm_done_click", task_ids=list(task_ids), content=content)
        self.submit_chat(f"「{content}」这件事我已经办完了。")

    def defer_alarm(self, task_ids: list[str], content: str) -> None:
        with self._state_lock:
            for tid in task_ids:
                self._deferred_ids.add(str(tid))
        self.obs.log("alarm_defer", task_ids=list(task_ids), content=content)
        self.request_snapshot()

    def set_tick_enabled(self, on: bool) -> None:
        if on and self._tick_interval_sec > 0:
            self.tick_timer.start()
        else:
            self.tick_timer.stop()

    def set_tick_interval(self, sec: int) -> None:
        self._tick_interval_sec = max(0, int(sec))
        if self._tick_interval_sec == 0:
            self.tick_timer.stop()
        else:
            self.tick_timer.setInterval(self._tick_interval_sec * 1000)
            if self.cfg.get("tick_enabled", True):
                self.tick_timer.start()

    def export_today_summary(self) -> Path:
        day = datetime.now().strftime("%Y%m%d")
        summary = self.obs.summarize_day(day)
        observe_data: dict[str, Any]
        if not self.db_path.exists():
            observe_data = {"unavailable": f"数据库尚不存在: {self.db_path.name}"}
        else:
            try:
                from observe import collect as observe_collect

                conn = _open_ro(self.db_path)
                try:
                    observe_data = observe_collect(conn, self.session, 1)
                finally:
                    conn.close()
            except Exception as exc:
                observe_data = {"unavailable": f"{type(exc).__name__}: {exc}"}

        out_obj = scrub_sensitive({"obs_summary": summary, "observe": observe_data})
        out_path = self.obs.root / f"summary_{day}.json"
        self.obs.root.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(out_obj, ensure_ascii=False, indent=2), encoding="utf-8")
        self.obs.log("export", path=str(out_path))
        return out_path
