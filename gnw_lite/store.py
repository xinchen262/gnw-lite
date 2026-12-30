from __future__ import annotations

import json
import sqlite3
import time
from contextlib import contextmanager
from pathlib import Path
from typing import Callable, Iterator, Sequence

from gnw_lite.models import (
    Clock,
    DialogueRole,
    DiscardReason,
    PendingBgItem,
    Record,
    RecordKind,
    RecordStatus,
    SystemClock,
    TrackType,
    Workspace,
    WorkspaceSlot,
    _assert_no_nonfinite_nested,
    clean_text,
)


class CASConflictError(RuntimeError):
    """Workspace 乐观锁版本号冲突异常。"""


def _build_fts5_trigram_query(cleaned_query: str, *, max_trigrams: int = 32) -> str:
    """
    将长度 >= 3 的已清洗查询切分为去重三元组并用 OR 拼接，
    避免整句短语匹配导致部分重合中文记忆被 FTS5 漏筛。
    """
    seen: set[str] = set()
    trigrams: list[str] = []
    for i in range(len(cleaned_query) - 2):
        tri = cleaned_query[i : i + 3]
        if tri not in seen:
            seen.add(tri)
            trigrams.append('"' + tri.replace('"', '""') + '"')
            if len(trigrams) >= max_trigrams:
                break
    return " OR ".join(trigrams)


class GNWStore:
    """
    GNW-Lite v1.5.1 高可靠性确定性存储底座：
    - 严格管理 SQLite 连接关闭与显式事务提交/回滚（防 Windows WAL 句柄占用）
    - 初始化一次性开启 WAL，校验 SQLite >= 3.34（FTS5 trigram + JSON1）
    - FTS5 trigram 按 OR 三元组 + BM25 粗筛，1-2 字短查询走 json_each + 转义 LIKE
    - 原子封装冷却地板重置、后台播报计数与同 Tick 闹钟批量记账
    """

    def __init__(self, db_path: str | Path, clock: Clock | None = None) -> None:
        raw_path = str(db_path)
        if raw_path == ":memory:" or raw_path.startswith("file::memory:"):
            raise ValueError("GNWStore 不支持 :memory:，请使用文件路径（pytest 中请传入 tmp_path）以保证 WAL 与重启恢复语义。")
        self.db_path = raw_path
        Path(self.db_path).parent.mkdir(parents=True, exist_ok=True)
        self.clock: Clock = clock or SystemClock()
        self._init_db()

    def _open_connection(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self.db_path, timeout=10.0, isolation_level=None)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA busy_timeout = 5000;")
        conn.execute("PRAGMA synchronous = NORMAL;")
        return conn

    @contextmanager
    def _read_conn(self) -> Iterator[sqlite3.Connection]:
        conn = self._open_connection()
        try:
            yield conn
        finally:
            conn.close()

    @contextmanager
    def _write_tx(self) -> Iterator[sqlite3.Connection]:
        conn = self._acquire_write_conn()
        try:
            yield conn
            if conn.in_transaction:
                conn.execute("COMMIT;")
        except Exception:
            if conn.in_transaction:
                conn.execute("ROLLBACK;")
            raise
        finally:
            conn.close()

    def _acquire_write_conn(self) -> sqlite3.Connection:
        """
        开启写事务连接（含瞬态错误重开重试）。

        背景：WAL 模式下最后一个连接关闭时 SQLite 会 checkpoint 并删除 -wal/-shm，
        而 Python sqlite3 的 -shm 映射是首个事务时才惰性建立的。高频 tick 场景下
        "连接已 open、-shm 尚未映射" 的窗口内被其他线程末次 close 删除共享内存文件，
        会让 BEGIN IMMEDIATE 返回 SQLITE_READONLY（attempt to write a readonly database）。
        该连接此后已不可用，只能关闭重开；重试有界（4 次），只吞瞬态错误，
        成功路径与事务语义、CAS、版本号完全不变。
        """
        last_error: sqlite3.OperationalError | None = None
        for _ in range(4):
            conn = self._open_connection()
            try:
                conn.execute("BEGIN IMMEDIATE;")
            except sqlite3.OperationalError as exc:
                conn.close()
                last_error = exc
                detail = str(exc).lower()
                if "readonly" in detail or "locked" in detail:
                    continue
                raise
            return conn
        assert last_error is not None
        raise last_error

    def _init_db(self) -> None:
        if sqlite3.sqlite_version_info < (3, 34, 0):
            raise RuntimeError(f"需要 SQLite >= 3.34.0 以支持 FTS5 trigram，当前版本: {sqlite3.sqlite_version}")

        # 仅在初始化阶段设置一次 WAL，避免高频并发读写争抢数据库头锁
        conn = self._open_connection()
        try:
            mode = conn.execute("PRAGMA journal_mode = WAL;").fetchone()[0]
            if str(mode).lower() != "wal":
                raise RuntimeError(f"启用 SQLite WAL 模式失败，当前 journal_mode={mode}")
            # 校验 JSON1（json_extract / json_each）可用
            conn.execute("SELECT json_extract('{\"ok\":true}', '$.ok'), value FROM json_each('[\"a\"]');").fetchone()
        finally:
            conn.close()

        with self._write_tx() as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS workspace (
                    session_id TEXT PRIMARY KEY,
                    current_goal TEXT NOT NULL DEFAULT '',
                    next_focus_json TEXT NOT NULL DEFAULT '[]',
                    active_slots_json TEXT NOT NULL DEFAULT '[]',
                    pending_bg_queue_json TEXT NOT NULL DEFAULT '[]',
                    ignition_count INTEGER NOT NULL DEFAULT 0,
                    last_ignition_at REAL,
                    last_bg_broadcast_at REAL,
                    version INTEGER NOT NULL DEFAULT 1,
                    updated_at REAL NOT NULL
                );
                """
            )
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS records (
                    id TEXT PRIMARY KEY,
                    session_id TEXT NOT NULL,
                    kind TEXT NOT NULL,
                    status TEXT NOT NULL DEFAULT 'active',
                    content TEXT NOT NULL,
                    keywords_json TEXT NOT NULL DEFAULT '[]',
                    importance REAL NOT NULL DEFAULT 0.5,
                    due_at REAL,
                    last_accessed_at REAL NOT NULL,
                    raw_prompt TEXT,
                    raw_response TEXT,
                    meta_json TEXT NOT NULL DEFAULT '{}',
                    created_at REAL NOT NULL
                );
                """
            )
            conn.execute(
                "CREATE INDEX IF NOT EXISTS idx_records_session_kind_time "
                "ON records(session_id, kind, status, created_at);"
            )
            conn.execute(
                "CREATE INDEX IF NOT EXISTS idx_records_due "
                "ON records(session_id, kind, status, due_at);"
            )
            conn.execute(
                """
                CREATE VIRTUAL TABLE IF NOT EXISTS records_fts USING fts5(
                    record_id UNINDEXED,
                    session_id UNINDEXED,
                    searchable_body,
                    tokenize='trigram'
                );
                """
            )

    # ------------------------------------------------------------------
    # Workspace 读写与 CAS 乐观锁（含深拷贝隔离与有界退避重试）
    # ------------------------------------------------------------------

    def get_or_create_workspace(
        self,
        session_id: str,
        *,
        seed_goal: str = "",
        seed_focus: list[str] | None = None,
    ) -> Workspace:
        with self._read_conn() as conn:
            row = conn.execute("SELECT * FROM workspace WHERE session_id = ?", (session_id,)).fetchone()
            if row is not None:
                return self._row_to_workspace(row)

        now = self.clock.now()
        focus = seed_focus or []
        with self._write_tx() as conn:
            conn.execute(
                """
                INSERT OR IGNORE INTO workspace (
                    session_id, current_goal, next_focus_json, active_slots_json,
                    pending_bg_queue_json, ignition_count, last_ignition_at,
                    last_bg_broadcast_at, version, updated_at
                ) VALUES (?, ?, ?, '[]', '[]', 0, NULL, NULL, 1, ?)
                """,
                (session_id, seed_goal, json.dumps(focus, ensure_ascii=False, allow_nan=False), now),
            )
            row = conn.execute("SELECT * FROM workspace WHERE session_id = ?", (session_id,)).fetchone()
        assert row is not None
        return self._row_to_workspace(row)

    def compare_and_swap_workspace(self, ws: Workspace) -> Workspace:
        """
        单次 CAS 原子提交：仅当数据库 version == ws.version 时更新并自增版本号。
        网络调用大模型期间严禁持写事务，仅在最终提交瞬间调用本方法。
        """
        now = self.clock.now()
        next_version = ws.version + 1
        with self._write_tx() as conn:
            cur = conn.execute(
                """
                UPDATE workspace
                SET current_goal = ?,
                    next_focus_json = ?,
                    active_slots_json = ?,
                    pending_bg_queue_json = ?,
                    ignition_count = ?,
                    last_ignition_at = ?,
                    last_bg_broadcast_at = ?,
                    version = ?,
                    updated_at = ?
                WHERE session_id = ? AND version = ?
                """,
                (
                    ws.current_goal,
                    json.dumps(ws.next_focus, ensure_ascii=False, allow_nan=False),
                    json.dumps([s.model_dump() for s in ws.active_slots], ensure_ascii=False, allow_nan=False),
                    json.dumps([q.model_dump() for q in ws.pending_bg_queue], ensure_ascii=False, allow_nan=False),
                    ws.ignition_count,
                    ws.last_ignition_at,
                    ws.last_bg_broadcast_at,
                    next_version,
                    now,
                    ws.session_id,
                    ws.version,
                ),
            )
            if cur.rowcount != 1:
                raise CASConflictError(
                    f"Workspace CAS 冲突: session={ws.session_id}, expected_version={ws.version}"
                )

        return ws.model_copy(update={"version": next_version, "updated_at": now})

    def mutate_workspace_with_retry(
        self,
        session_id: str,
        mutator: Callable[[Workspace], Workspace],
        *,
        max_retries: int = 5,
        base_backoff_sec: float = 0.005,
    ) -> Workspace:
        """带次数上限与退避的 CAS 包装器，防止高频 tick 入队与 user_input 提交产生活锁。"""
        attempt = 0
        while True:
            current = self.get_or_create_workspace(session_id)
            candidate = mutator(current.model_copy(deep=True))
            if candidate.session_id != session_id:
                raise ValueError(f"mutator 禁止修改 session_id: {candidate.session_id} != {session_id}")
            if candidate.version != current.version:
                raise ValueError(f"mutator 禁止手改 version: {candidate.version} != {current.version}")
            try:
                return self.compare_and_swap_workspace(candidate)
            except CASConflictError:
                attempt += 1
                if attempt > max_retries:
                    raise
                if base_backoff_sec > 0:
                    time.sleep(base_backoff_sec * (2 ** (attempt - 1)))

    @staticmethod
    def _row_to_workspace(row: sqlite3.Row) -> Workspace:
        return Workspace(
            session_id=row["session_id"],
            current_goal=row["current_goal"],
            next_focus=json.loads(row["next_focus_json"]),
            active_slots=[WorkspaceSlot(**item) for item in json.loads(row["active_slots_json"])],
            pending_bg_queue=[PendingBgItem(**item) for item in json.loads(row["pending_bg_queue_json"])],
            ignition_count=row["ignition_count"],
            last_ignition_at=row["last_ignition_at"],
            last_bg_broadcast_at=row["last_bg_broadcast_at"],
            version=row["version"],
            updated_at=row["updated_at"],
        )

    # ------------------------------------------------------------------
    # Records 写入、三态生命周期与原子状态流转
    # ------------------------------------------------------------------

    @staticmethod
    def _sync_fts_row(conn: sqlite3.Connection, rec: Record) -> None:
        conn.execute("DELETE FROM records_fts WHERE record_id = ?", (rec.id,))
        if rec.kind in (RecordKind.FACT, RecordKind.TASK) and rec.status == RecordStatus.ACTIVE:
            # 索引体与查询侧对称清洗：正文与每个关键词分别 clean 后再拼接，
            # 保留空格边界，避免跨字段拼接出原文不存在的伪三元组。
            cleaned_parts = [
                part
                for part in (clean_text(rec.content), *(clean_text(k) for k in rec.keywords))
                if part
            ]
            searchable = " ".join(cleaned_parts)
            if searchable:
                conn.execute(
                    "INSERT INTO records_fts (record_id, session_id, searchable_body) VALUES (?, ?, ?)",
                    (rec.id, rec.session_id, searchable),
                )

    def insert_record(self, rec: Record) -> Record:
        with self._write_tx() as conn:
            conn.execute(
                """
                INSERT INTO records (
                    id, session_id, kind, status, content, keywords_json,
                    importance, due_at, last_accessed_at, raw_prompt,
                    raw_response, meta_json, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    rec.id,
                    rec.session_id,
                    rec.kind.value,
                    rec.status.value,
                    rec.content,
                    json.dumps(rec.keywords, ensure_ascii=False, allow_nan=False),
                    rec.importance,
                    rec.due_at,
                    rec.last_accessed_at,
                    rec.raw_prompt,
                    rec.raw_response,
                    json.dumps(rec.meta, ensure_ascii=False, allow_nan=False),
                    rec.created_at,
                ),
            )
            self._sync_fts_row(conn, rec)
        return rec

    def insert_dialogue(
        self,
        session_id: str,
        *,
        role: DialogueRole,
        content: str,
        track: TrackType,
        extra_meta: dict[str, object] | None = None,
    ) -> Record:
        """统一对话落盘入口，确保 track 与 role 元数据规范一致。"""
        now = self.clock.now()
        meta: dict[str, object] = {"track": track.value, "role": role.value}
        if extra_meta:
            meta.update(extra_meta)
        return self.insert_record(
            Record(
                session_id=session_id,
                kind=RecordKind.DIALOGUE,
                status=RecordStatus.ACTIVE,
                content=content,
                importance=0.0,
                last_accessed_at=now,
                created_at=now,
                meta=meta,
            )
        )

    def get_record(self, record_id: str) -> Record | None:
        with self._read_conn() as conn:
            row = conn.execute("SELECT * FROM records WHERE id = ?", (record_id,)).fetchone()
        return self._row_to_record(row) if row else None

    def update_record_status(self, session_id: str, record_id: str, new_status: RecordStatus) -> bool:
        """更新记录三态（active / superseded / done），并双向同步 FTS5 索引。"""
        with self._write_tx() as conn:
            cur = conn.execute(
                "UPDATE records SET status = ? WHERE session_id = ? AND id = ?",
                (new_status.value, session_id, record_id),
            )
            if cur.rowcount != 1:
                return False
            row = conn.execute("SELECT * FROM records WHERE id = ?", (record_id,)).fetchone()
            assert row is not None
            self._sync_fts_row(conn, self._row_to_record(row))
            return True

    def record_bg_surface(self, session_id: str, record_id: str, now_epoch: float | None = None) -> Record | None:
        """
        原子记录车道三后台播报：
        - bg_surface_count += 1, last_surfaced_at = now
        - 严格不修改 last_accessed_at（斩断正反馈自激）
        """
        ts = self.clock.now() if now_epoch is None else now_epoch
        with self._write_tx() as conn:
            row = conn.execute(
                "SELECT * FROM records WHERE session_id = ? AND id = ?",
                (session_id, record_id),
            ).fetchone()
            if row is None:
                return None
            meta = json.loads(row["meta_json"])
            meta["bg_surface_count"] = int(meta.get("bg_surface_count", 0)) + 1
            meta["last_surfaced_at"] = ts
            conn.execute(
                "UPDATE records SET meta_json = ? WHERE session_id = ? AND id = ?",
                (json.dumps(meta, ensure_ascii=False, allow_nan=False), session_id, record_id),
            )
            updated = conn.execute("SELECT * FROM records WHERE id = ?", (record_id,)).fetchone()
        assert updated is not None
        return self._row_to_record(updated)

    def reset_bg_surface_count_on_user_hit(
        self,
        session_id: str,
        record_ids: Sequence[str],
        now_epoch: float | None = None,
    ) -> list[Record]:
        """
        原子记录车道一用户命中（v1.5.1 补丁 1）：
        - 刷新 last_accessed_at = now
        - 将 bg_surface_count 重置为 0，但严格保留 last_surfaced_at（24h 冷却地板不动）
        """
        if not record_ids:
            return []
        ts = self.clock.now() if now_epoch is None else now_epoch
        results: list[Record] = []
        with self._write_tx() as conn:
            for rid in dict.fromkeys(record_ids):
                row = conn.execute(
                    "SELECT * FROM records WHERE session_id = ? AND id = ?",
                    (session_id, rid),
                ).fetchone()
                if row is None:
                    continue
                meta = json.loads(row["meta_json"])
                meta["bg_surface_count"] = 0
                conn.execute(
                    "UPDATE records SET last_accessed_at = ?, meta_json = ? WHERE session_id = ? AND id = ?",
                    (ts, json.dumps(meta, ensure_ascii=False, allow_nan=False), session_id, rid),
                )
                updated = conn.execute("SELECT * FROM records WHERE id = ?", (rid,)).fetchone()
                if updated is not None:
                    results.append(self._row_to_record(updated))
        return results

    def cache_record_embedding(
        self,
        session_id: str,
        record_id: str,
        embedding: Sequence[float],
        embed_model: str,
    ) -> Record | None:
        """
        v1.5.2 增量：把记忆向量旁路缓存进 records.meta_json（每条记忆终身只算 1 次）。

        - 复用 models 侧递归 NaN/Inf 校验 + allow_nan=False 落盘，防止非法浮点击穿余弦比较
          （余弦分母为 NaN 时所有相似度比较恒为 False，等价于静默漏召回）
        - 纯旁路：不触碰 status / last_accessed_at / version，不参与 CAS
        """
        if not embedding:
            raise ValueError("embedding 不得为空向量")
        vec = [float(x) for x in embedding]
        _assert_no_nonfinite_nested(vec, f"embedding[{record_id}]")

        ts = self.clock.now()
        with self._write_tx() as conn:
            row = conn.execute(
                "SELECT meta_json FROM records WHERE session_id = ? AND id = ?",
                (session_id, record_id),
            ).fetchone()
            if row is None:
                return None
            meta = json.loads(row["meta_json"])
            meta["embedding"] = vec
            meta["embed_model"] = embed_model
            meta["embedding_at"] = ts
            conn.execute(
                "UPDATE records SET meta_json = ? WHERE session_id = ? AND id = ?",
                (json.dumps(meta, ensure_ascii=False, allow_nan=False), session_id, record_id),
            )
            updated = conn.execute("SELECT * FROM records WHERE id = ?", (record_id,)).fetchone()
        return self._row_to_record(updated) if updated is not None else None

    def set_record_bg_muted(self, session_id: str, record_id: str, muted: bool) -> Record | None:
        """原子切换单条记忆的后台主动提醒静默开关（meta.bg_muted），不触碰热度或状态。"""
        with self._write_tx() as conn:
            row = conn.execute(
                "SELECT * FROM records WHERE session_id = ? AND id = ?",
                (session_id, record_id),
            ).fetchone()
            if row is None:
                return None
            meta = json.loads(row["meta_json"])
            meta["bg_muted"] = bool(muted)
            conn.execute(
                "UPDATE records SET meta_json = ? WHERE session_id = ? AND id = ?",
                (json.dumps(meta, ensure_ascii=False, allow_nan=False), session_id, record_id),
            )
            updated = conn.execute("SELECT * FROM records WHERE id = ?", (record_id,)).fetchone()
        return self._row_to_record(updated) if updated is not None else None

    def record_alarm_reminders(
        self,
        session_id: str,
        task_ids: Sequence[str],
        now_epoch: float | None = None,
    ) -> list[Record]:
        """
        原子记录车道二批量闹钟提醒（仅更新实际进入本轮广播槽位的任务）：
        - reminder_count += 1, last_reminded_at = now（持久化至 meta_json，重启不归零）
        - 若任务已超期 >= 24h，标记 alarm_wrapup_sent = True（完成最后一次收口提醒后移出自动弹窗队列）
        - 严格不刷新 last_accessed_at
        """
        if not task_ids:
            return []
        ts = self.clock.now() if now_epoch is None else now_epoch
        results: list[Record] = []
        with self._write_tx() as conn:
            for tid in dict.fromkeys(task_ids):
                row = conn.execute(
                    "SELECT * FROM records WHERE session_id = ? AND id = ? AND kind = 'task'",
                    (session_id, tid),
                ).fetchone()
                if row is None:
                    continue
                meta = json.loads(row["meta_json"])
                meta["reminder_count"] = int(meta.get("reminder_count", 0)) + 1
                meta["last_reminded_at"] = ts
                due_val = row["due_at"]
                if due_val is not None and (ts - float(due_val)) >= 24.0 * 3600.0:
                    meta["alarm_wrapup_sent"] = True
                conn.execute(
                    "UPDATE records SET meta_json = ? WHERE session_id = ? AND id = ?",
                    (json.dumps(meta, ensure_ascii=False, allow_nan=False), session_id, tid),
                )
                updated = conn.execute("SELECT * FROM records WHERE id = ?", (tid,)).fetchone()
                if updated is not None:
                    results.append(self._row_to_record(updated))
        return results

    def log_queue_discard(
        self,
        session_id: str,
        item: PendingBgItem,
        reason: DiscardReason,
    ) -> Record:
        """v1.5.1 边界注记：待播队列任何静默丢弃均须落盘 ignition_log 附 discard_reason。"""
        now = self.clock.now()
        return self.insert_record(
            Record(
                session_id=session_id,
                kind=RecordKind.IGNITION_LOG,
                status=RecordStatus.ACTIVE,
                content=f"queue_discard:{item.record_id}:{reason.value}",
                importance=0.0,
                last_accessed_at=now,
                created_at=now,
                meta={
                    "track": TrackType.BACKGROUND.value,
                    "ignited": False,
                    "discard_reason": reason.value,
                    "discarded_record_id": item.record_id,
                    "score": item.score,
                    "source_goal": item.source_goal,
                },
            )
        )

    # ------------------------------------------------------------------
    # 检索与车道扫描查询
    # ------------------------------------------------------------------

    def list_active_memories(self, session_id: str, *, kind: RecordKind | None = None) -> list[Record]:
        with self._read_conn() as conn:
            if kind is not None:
                rows = conn.execute(
                    """
                    SELECT * FROM records
                    WHERE session_id = ? AND kind = ? AND status = 'active'
                    ORDER BY created_at ASC, id ASC
                    """,
                    (session_id, kind.value),
                ).fetchall()
            else:
                rows = conn.execute(
                    """
                    SELECT * FROM records
                    WHERE session_id = ? AND kind IN ('fact', 'task') AND status = 'active'
                    ORDER BY created_at ASC, id ASC
                    """,
                    (session_id,),
                ).fetchall()
        return [self._row_to_record(r) for r in rows]

    def list_recent_active_drafts(
        self,
        session_id: str,
        now_epoch: float,
        *,
        within_seconds: float = 1800.0,
        exclude_ids: Sequence[str] | set[str] = (),
        limit: int = 3,
    ) -> list[Record]:
        """返回同会话近 within_seconds 内写入、且不在 exclude_ids 中的最新活跃记忆（上限 limit 条）。"""
        if limit <= 0 or within_seconds <= 0.0:
            return []
        cutoff = now_epoch - within_seconds
        excluded = set(exclude_ids)
        with self._read_conn() as conn:
            rows = conn.execute(
                """
                SELECT * FROM records
                WHERE session_id = ?
                  AND kind IN ('fact', 'task')
                  AND status = 'active'
                  AND created_at >= ?
                  AND created_at <= ?
                ORDER BY created_at DESC, rowid DESC
                """,
                (session_id, cutoff, now_epoch),
            ).fetchall()
        out: list[Record] = []
        for row in rows:
            if row["id"] in excluded:
                continue
            out.append(self._row_to_record(row))
            if len(out) >= limit:
                break
        return out

    def list_due_alarms(self, session_id: str, now_epoch: float, horizon_hours: float = 2.0) -> list[Record]:
        """扫描进入截止前 2h 视界（含 0~72h 内待收口超期任务、排除已退场任务）的活跃任务，确定性全序排列。"""
        horizon_epoch = now_epoch + horizon_hours * 3600.0
        with self._read_conn() as conn:
            rows = conn.execute(
                """
                SELECT * FROM records
                WHERE session_id = ?
                  AND kind = 'task'
                  AND status = 'active'
                  AND due_at IS NOT NULL
                  AND due_at <= ?
                ORDER BY due_at ASC, importance DESC, created_at ASC, id ASC
                """,
                (session_id, horizon_epoch),
            ).fetchall()
        records = [self._row_to_record(r) for r in rows]
        return [rec for rec in records if not rec.is_alarm_retired(now_epoch)]

    def prefilter_memories_lexical(self, session_id: str, query: str, limit: int = 30) -> list[Record]:
        """
        全链路对称词面粗筛（接收原始查询，内部统一 clean_text）：
        - 空清洗串返回 []（天然过滤 % _ [ " , 等符号注入）
        - 1-2 字短查询对 clean_text 后文本做对称包含判定（消除“睡了觉” vs “睡觉”停用词邻接漏召回）
        - >=3 字查询走清洗后三元组 OR 匹配 FTS5 trigram + BM25 排序
        """
        cleaned_query = clean_text(query)
        if not cleaned_query or limit <= 0:
            return []

        with self._read_conn() as conn:
            if len(cleaned_query) <= 2:
                # 对称包含判定：清洗会剔除停用词从而创造新邻接（如 "睡了觉"->"睡觉"），
                # 原文 LIKE 不是清洗后包含的超集，会漏召回冻结 R=1.0 的记忆。
                # 故在清洗后文本上判定（与 FTS 索引体、R_i 计算同一 clean_text）。
                # 原型规模容忍 O(N) 扫描（与每 tick 全量打分一致）；注入字符经 clean 后必为空，天然不误命中。
                rows = conn.execute(
                    """
                    SELECT * FROM records
                    WHERE session_id = ?
                      AND kind IN ('fact', 'task')
                      AND status = 'active'
                    ORDER BY created_at DESC, id ASC
                    """,
                    (session_id,),
                ).fetchall()
                matched: list[Record] = []
                for row in rows:
                    rec = self._row_to_record(row)
                    if cleaned_query in clean_text(rec.content) or any(
                        cleaned_query in clean_text(k) for k in rec.keywords
                    ):
                        matched.append(rec)
                        if len(matched) >= limit:
                            break
                return matched
            else:
                fts_query = _build_fts5_trigram_query(cleaned_query)
                rows = conn.execute(
                    """
                    SELECT r.* FROM records r
                    JOIN records_fts f ON r.id = f.record_id
                    WHERE f.session_id = ?
                      AND r.status = 'active'
                      AND records_fts MATCH ?
                    ORDER BY bm25(records_fts) ASC, r.created_at DESC, r.id ASC
                    LIMIT ?
                    """,
                    (session_id, fts_query, limit),
                ).fetchall()
        return [self._row_to_record(r) for r in rows]

    # ------------------------------------------------------------------
    # v1.5.1 补丁 2：分离式对话窗口 vs 新颖度检查集
    # ------------------------------------------------------------------

    def get_recent_user_dialogues(self, session_id: str, max_turns: int = 6) -> list[Record]:
        """广播上下文窗口：取最近 max_turns 轮 user_input 交互（每轮含 user+assistant 最多 2 条），自主消息绝不占位。"""
        max_messages = max(0, max_turns * 2)
        if max_messages == 0:
            return []
        with self._read_conn() as conn:
            rows = conn.execute(
                """
                SELECT * FROM records
                WHERE session_id = ?
                  AND kind = 'dialogue'
                  AND json_extract(meta_json, '$.track') = 'user_input'
                ORDER BY created_at DESC, rowid DESC
                LIMIT ?
                """,
                (session_id, max_messages),
            ).fetchall()
        return [self._row_to_record(r) for r in reversed(rows)]

    def get_latest_autonomous_reminder(
        self,
        session_id: str,
        now_epoch: float,
        within_hours: float = 24.0,
    ) -> Record | None:
        """单独附带最近 1 条 24h 内自主提醒（alarm / background），支撑追问衔接而不挤占对话窗。"""
        cutoff = now_epoch - within_hours * 3600.0
        with self._read_conn() as conn:
            row = conn.execute(
                """
                SELECT * FROM records
                WHERE session_id = ?
                  AND kind = 'dialogue'
                  AND json_extract(meta_json, '$.track') IN ('alarm', 'background')
                  AND created_at >= ?
                  AND created_at <= ?
                ORDER BY created_at DESC, rowid DESC
                LIMIT 1
                """,
                (session_id, cutoff, now_epoch),
            ).fetchone()
        return self._row_to_record(row) if row else None

    def get_novelty_history_texts(
        self,
        session_id: str,
        *,
        user_turns: int = 6,
        auto_broadcasts: int = 6,
    ) -> list[str]:
        """上下文新颖度 C_i 检查集：最近 6 轮用户对话 ∪ 最近 6 条自主广播。"""
        with self._read_conn() as conn:
            user_rows = conn.execute(
                """
                SELECT content FROM records
                WHERE session_id = ?
                  AND kind = 'dialogue'
                  AND json_extract(meta_json, '$.track') = 'user_input'
                ORDER BY created_at DESC, rowid DESC
                LIMIT ?
                """,
                (session_id, max(0, user_turns * 2)),
            ).fetchall()
            auto_rows = conn.execute(
                """
                SELECT content FROM records
                WHERE session_id = ?
                  AND kind = 'dialogue'
                  AND json_extract(meta_json, '$.track') IN ('alarm', 'background')
                ORDER BY created_at DESC, rowid DESC
                LIMIT ?
                """,
                (session_id, max(0, auto_broadcasts)),
            ).fetchall()
        seen: set[str] = set()
        merged: list[str] = []
        for r in [*user_rows, *auto_rows]:
            text = r["content"]
            if text not in seen:
                seen.add(text)
                merged.append(text)
        return merged

    def count_bg_broadcasts_in_window(self, session_id: str, window_start_epoch: float, now_epoch: float) -> int:
        """统计半开区间 [window_start_epoch, now_epoch) 内后台主动广播次数（用于 BG_DAILY_BUDGET=8）。"""
        if window_start_epoch >= now_epoch:
            return 0
        with self._read_conn() as conn:
            row = conn.execute(
                """
                SELECT COUNT(*) AS cnt FROM records
                WHERE session_id = ?
                  AND kind = 'ignition_log'
                  AND json_extract(meta_json, '$.track') = 'background'
                  AND json_extract(meta_json, '$.ignited') = 1
                  AND created_at >= ?
                  AND created_at < ?
                """,
                (session_id, window_start_epoch, now_epoch),
            ).fetchone()
        return int(row["cnt"]) if row else 0

    def list_recent_bg_surfaced_records(
        self,
        session_id: str,
        window_start_epoch: float,
        now_epoch: float,
    ) -> list[Record]:
        """返回窗口 [window_start_epoch, now_epoch] 内后台实际播报过的源记忆记录（供主题级向量冷却使用）。"""
        if window_start_epoch > now_epoch:
            return []
        with self._read_conn() as conn:
            rows = conn.execute(
                """
                SELECT meta_json FROM records
                WHERE session_id = ?
                  AND kind = 'dialogue'
                  AND json_extract(meta_json, '$.track') = 'background'
                  AND created_at >= ?
                  AND created_at <= ?
                ORDER BY created_at DESC, rowid DESC
                """,
                (session_id, window_start_epoch, now_epoch),
            ).fetchall()
        surfaced_ids: list[str] = []
        seen: set[str] = set()
        for row in rows:
            try:
                meta = json.loads(row["meta_json"] or "{}")
            except Exception:
                continue
            rid = meta.get("surfaced_record_id")
            if isinstance(rid, str) and rid and rid not in seen:
                seen.add(rid)
                surfaced_ids.append(rid)
        if not surfaced_ids:
            return []
        out: list[Record] = []
        for rid in surfaced_ids:
            rec = self.get_record(rid)
            if rec is not None:
                out.append(rec)
        return out

    def list_ignition_logs(self, session_id: str) -> list[Record]:
        with self._read_conn() as conn:
            rows = conn.execute(
                """
                SELECT * FROM records
                WHERE session_id = ? AND kind = 'ignition_log'
                ORDER BY created_at ASC, rowid ASC
                """,
                (session_id,),
            ).fetchall()
        return [self._row_to_record(r) for r in rows]

    @staticmethod
    def _row_to_record(row: sqlite3.Row) -> Record:
        return Record(
            id=row["id"],
            session_id=row["session_id"],
            kind=RecordKind(row["kind"]),
            status=RecordStatus(row["status"]),
            content=row["content"],
            keywords=json.loads(row["keywords_json"]),
            importance=row["importance"],
            due_at=row["due_at"],
            last_accessed_at=row["last_accessed_at"],
            raw_prompt=row["raw_prompt"],
            raw_response=row["raw_response"],
            meta=json.loads(row["meta_json"]),
            created_at=row["created_at"],
        )