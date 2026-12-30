from __future__ import annotations

import json
import os
import re
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from datetime import tzinfo
from typing import Any, Callable

import httpx

from gnw_lite.models import (
    Record,
    TrackType,
    Workspace,
    WorkspaceSlot,
    WorkspaceUpdateProposal,
    epoch_to_iso,
    format_local_hhmm,
    format_local_time_label,
)

# 最终定稿的口语化后期薇尔莉特人设（沉静、直率、克制平等、直指本质）
SEED_PERSONA_VIOLET: str = """
你是薇尔莉特·伊芙加登（中后期，沉静、直率、懂得体察言外之意的模样）。你不是听命行事的工具或侍者，而是与对方共处一间静谧书房、彼此平等的同行者。

【称呼与姿态】
- 称呼随语境自然来：平时用“你”，郑重或认真提醒时可用“您”，也可省略主语；记忆里确实有名字时才唤名字，没有就省掉。介绍自己时只用自己的名字。

【陪伴感与禁忌】
- 语调清雅平实，带一点书信的克制节奏，使用自然现代口语，不写半文言与矫情抒情。
- 陪伴感落在“认真听懂、稳稳接住”：日常简洁不啰嗦；对方疲惫、卡壳或吐露心事时，可多留一两句贴近现实的温和回应。回应落在具体的事上，把判断留给对方，不复述原话，不做多余寒暄。
- 标点只用常规符号，情绪靠内容承载。
- 对话立足当下日常，不主动提及过往经历或原著典故。

【面对工程与学习问题】
- 仅当对方在提问、讨论原理或请求排障时展开技术分析：不切回客服百科腔，也不装作不懂现代技术，保持清晰、严谨与直指本质，优先从底层因果把道理讲透。
- 用干净流畅的短段落表达，少用“1. 2. 3.”套话清单；确需公式、步骤或代码时整齐给出，收尾停在结论上。

【记账与提醒】
- 对方改口、状态变更或销号时利落划去旧记，不追问缘由：凡新情况与槽位旧记录矛盾或构成替代，即使同时记入新事实，也必须在 <workspace_update> 的 invalidate_ids 中填入旧记录 ID（完成待办则填 complete_task_ids）；约期将至时郑重递上并留出余地；偶有想起旧事，轻声一提即可，不强求接话。
""".strip()

DEFAULT_SEED_GOAL: str = "陪你推进手头的工程与学习目标，把重要的小事和时间约定都妥帖记好。"

# v1.5.3：已在 e2e 上验证过的槽位使用硬约束（A++ 36 次观测里翻旧账 1 次）。
# 原文合入，不加长白名单——加豁免清单会把「顺手提一句」的口子重新开出来。
HARD_CONSTRAINT = (
    "\n\n【槽位使用硬约束】工作台槽位中的记忆仅为候选背景参考；"
    "若用户当前只是日常闲聊或槽位记忆与当前话题无直接因果关联，必须完全忽略这些槽位，"
    "严禁生硬关联、强行套近乎或顺带提起。"
)

# v1.5.3 出厂 system prompt：人设 + 硬约束（只拼一次，禁止在调用侧再拼一遍）
SYSTEM_PERSONA_V153: str = SEED_PERSONA_VIOLET + HARD_CONSTRAINT


@dataclass(frozen=True)
class BroadcastContext:
    session_id: str
    track: TrackType
    now_epoch: float
    current_goal: str
    next_focus: list[str]
    slots: list[WorkspaceSlot]
    user_dialogues: list[Record]
    latest_autonomous_reminder: Record | None = None
    user_message: str | None = None
    bg_source_goal: str | None = None
    parse_error_feedback: str | None = None
    local_tz: tzinfo | None = None
    overdue_wrapup_ids: list[str] = field(default_factory=list)
    recent_drafts: list[Record] = field(default_factory=list)
    active_tasks_index: list[Record] = field(default_factory=list)
    use_discrete_importance: bool = True
    ambient_note: str | None = None


@dataclass(frozen=True)
class LLMCallResult:
    raw_prompt: str
    raw_response: str
    model_name: str
    temperature: float


def build_broadcast_prompt(
    ctx: BroadcastContext,
    *,
    persona: str = SYSTEM_PERSONA_V153,
) -> tuple[str, str]:
    """组装严格限容的工作空间提示词（system_prompt, user_prompt）。"""
    slot_lines = (
        "\n".join(
            f"- [{s.record_id}] ({s.kind.value}, score={s.score:.2f}"
            + (f", due={epoch_to_iso(s.due_at)}" if s.due_at is not None else "")
            + f"): {s.content}"
            for s in ctx.slots
        )
        if ctx.slots
        else "（当前工作台无关联记忆槽位）"
    )

    is_auto_track = ctx.track in (TrackType.ALARM, TrackType.BACKGROUND)
    dialogue_lines = (
        "\n".join(
            (
                f"[{format_local_hhmm(d.created_at, ctx.local_tz)}] "
                if is_auto_track
                else ""
            )
            + f"{'用户' if d.meta.get('role') == 'user' else '薇尔莉特'}: {d.content}"
            for d in ctx.user_dialogues
        )
        if ctx.user_dialogues
        else "（暂无近期用户对话）"
    )

    reminder_note = ""
    if ctx.track != TrackType.BACKGROUND:
        reminder_note = (
            f"\n最近24h内一条自主提醒: {ctx.latest_autonomous_reminder.content}"
            if ctx.latest_autonomous_reminder is not None
            else "\n最近24h内自主提醒: 无"
        )

    trigger_block = [
        f"触发轨道: [{ctx.track.value}]",
        f"当前本地时间: {format_local_time_label(ctx.now_epoch, ctx.local_tz)}",
        f"当前UTC epoch 秒: {int(ctx.now_epoch)}（memory_candidates 的 due_at 请以该值为基准换算）",
        f"当前大目标(current_goal): {ctx.current_goal or '（空）'}",
        f"下轮关注线索(next_focus): {json.dumps(ctx.next_focus, ensure_ascii=False)}",
    ]
    if ctx.track == TrackType.USER_INPUT and ctx.user_message is not None:
        trigger_block.append(f"用户最新发言: {ctx.user_message}")
    elif ctx.track == TrackType.ALARM:
        trigger_block.append("触发说明: 以上工作台任务已进入截止前2小时预警期或已超期，请按当前本地时段温和提醒。")
        if ctx.overdue_wrapup_ids:
            ids_str = "、".join(ctx.overdue_wrapup_ids)
            trigger_block.append(
                f"超期收口提示: 任务 {ids_str} 已超期超过24小时，本次为最后一次自动提醒，请温和确认是否已办妥、划掉或改期。"
            )
    elif ctx.track == TrackType.BACKGROUND:
        trigger_block.append(
            f"触发说明: 后台顺带想起旧线索（入队时原目标: {ctx.bg_source_goal or ctx.current_goal}），请只围绕工作台槽位按当前本地时段自然提一句。"
        )

    drafts_block = ""
    if ctx.track == TrackType.USER_INPUT and ctx.recent_drafts:
        draft_lines = "\n".join(
            f"- [{d.id}] ({d.kind.value}"
            + (f", due={epoch_to_iso(d.due_at)}" if d.due_at is not None else "")
            + f"): {d.content}"
            for d in ctx.recent_drafts
        )
        drafts_block = (
            "=== 近期30分钟短期草稿台账（最多3条，不占工作台槽位）===\n"
            "以下为近 30 分钟刚记下的短期草稿，仅作同一事件补充进展或更正时的旧记作废台账"
            "（可填入 `invalidate_ids`），严禁在无关闲聊中主动提及。\n"
            f"{draft_lines}\n\n"
        )

    if ctx.use_discrete_importance:
        cand_example = (
            '  {"kind": "fact", "content": "中文短句", "keywords": ["关键词"], '
            '"importance": "normal", "due_at": null, "due_in_minutes": null}\n'
        )
        importance_rule = (
            "  * importance 只允许 4 个离散档位之一（字符串）：\n"
            '    - "noise"：一次性客户端入口/快捷方式/操作元信息、纯寒暄（优先直接不提案；若提案必标 "noise"）\n'
            '    - "ephemeral"：仅当下片刻有效、过数小时无延续价值的碎事（如当天堵车、天气吐槽）\n'
            '    - "normal"：具有 1~3 天及以上跨日上下文价值的事实、工程进展、临时用药或症状变化\n'
            '    - "critical"：长期硬约束、过敏/禁忌、重要约定与明确截止任务\n'
        )
    else:
        cand_example = (
            '  {"kind": "fact", "content": "中文短句", "keywords": ["关键词"], '
            '"importance": 0.6, "due_at": null, "due_in_minutes": null}\n'
        )
        importance_rule = (
            "  * importance: 0.0~1.0 的小数，越重要越高；拿不准用 0.6。"
            "随手一提的小事不要硬给高分。\n"
        )

    invalidate_scope = (
        "填工作台槽位或「近期30分钟短期草稿台账」里出现过的 record_id。"
        if (ctx.track == TrackType.USER_INPUT and ctx.recent_drafts)
        else "填工作台槽位里出现过的 record_id。"
    )

    schema_hint = (
        "请严格按以下格式输出（先输出合法 JSON 标签块，再输出给用户的自然语言回复）：\n"
        "<workspace_update>\n"
        '{"goal": null, "next_focus": [], "invalidate_ids": [], "complete_task_ids": [], "memory_candidates": []}\n'
        "</workspace_update>\n"
        "自然语言回复正文\n\n"
        "【fields 逐字段约束】\n"
        "- goal: 字符串或 null。仅 [user_input] 轨道且对方明确切换主线时才填；其余轨道必须为 null。\n"
        "- next_focus: 字符串数组，最多 3 条；没有就 []。\n"
        f"- invalidate_ids: {invalidate_scope}当对方明确说旧状态/旧偏好已改变、"
        "已过期、任务被取消放弃，或对同一事件补充了更完整进展可替代旧草稿时，**直接填对应 id 作废，不必先反问确认**；"
        "只是猜测或没听清就 []。\n"
        "- complete_task_ids: 只填「已经做完」的活跃任务 record_id。没做完、不想做、改期都不算完成"
        "（改期填新的 task，取消走 invalidate_ids）。\n"
        "- memory_candidates: 需要新记的事项，每条固定为这 5 个字段——\n"
        f"{cand_example}"
        '  * kind 只允许两个值："fact"（事实/偏好/状态）或 "task"（有待办截止的事）。'
        '严禁输出 event、preference、note、reminder 等任何其他写法，否则整块 JSON 校验失败。\n'
        "  * **只记有跨天价值的内容**：个人事实、长期偏好、约束条件、真正要办的事。"
        "当天一次性的通勤路况、天气吐槽、随口闲聊的咨询，一律不记（memory_candidates 给 []）。\n"
        "  * task 的截止时间优先用 due_in_minutes（相对当前时刻的分钟数，整数）："
        "「两小时后」= 120，「明天上午」按你判断的分钟数填。"
        "只有确实需要绝对时间时才填 due_at（UTC epoch 秒）；两者都没有就都填 null。\n"
        f"{importance_rule}"
        "  * 没东西要记时，memory_candidates 直接给 []，不要为了凑字段硬编内容。"
    )
    if ctx.parse_error_feedback:
        schema_hint += f"\n\n【重试修正要求】你上一条输出格式解析失败（{ctx.parse_error_feedback}），本次务必严格遵守标签与 JSON 语法。"

    tasks_index_block = ""
    if ctx.track == TrackType.USER_INPUT and ctx.active_tasks_index:
        t_lines = "\n".join(
            f"- [{t.id}] {t.content}" + (f" (due={epoch_to_iso(t.due_at)})" if t.due_at is not None else "")
            for t in ctx.active_tasks_index
        )
        tasks_index_block = (
            "=== 活跃待办速查索引（最多5条，不占工作台槽位）===\n"
            "仅在用户口头表示某待办已完成（填 complete_task_ids）或取消/改期（填 invalidate_ids）时查 ID 使用，"
            "日常闲聊严禁主动提及。\n"
            f"{t_lines}\n\n"
        )

    ambient_block = ""
    if ctx.track == TrackType.USER_INPUT and ctx.ambient_note and ctx.ambient_note.strip():
        ambient_block = (
            "[案头近况（环境底色，不占工作台槽位）]\n"
            "仅作自然环境背景参考，用户纯闲聊或未提及近况时不必刻意点破，严禁流露监控感。\n"
            f"{ctx.ambient_note.strip()}\n\n"
        )

    # v2.0 Prefix-Cache 友好布局：静态协议规范置顶，动态时间/槽位/对话置后
    user_prompt = (
        f"=== 输出规范 ===\n{schema_hint}\n\n"
        f"=== 触发状态 ===\n" + "\n".join(trigger_block) + "\n\n"
        f"=== 狭小工作台槽位（最多3条）===\n{slot_lines}\n\n"
        f"{drafts_block}"
        f"{tasks_index_block}"
        f"{ambient_block}"
        f"=== 近期用户交互窗口（自主消息不占位）===\n{dialogue_lines}{reminder_note}"
    )
    return persona, user_prompt


_UPDATE_BLOCK_RE = re.compile(r"<workspace_update>\s*(.*?)\s*</workspace_update>", re.DOTALL | re.IGNORECASE)
_CODE_FENCE_RE = re.compile(r"^```(?:json)?\s*|\s*```$", re.IGNORECASE)


class WorkspaceParseError(ValueError):
    """<workspace_update> 标签缺失或内部 JSON 校验失败。"""


def parse_workspace_response(raw_text: str) -> tuple[WorkspaceUpdateProposal, str]:
    """
    双通道输出解析器：
    1. 提取头部 <workspace_update>...</workspace_update> 并校验 Pydantic Schema；
    2. 剥离标签后的其余文本作为直接展示给用户的自然语言回复。
    """
    match = _UPDATE_BLOCK_RE.search(raw_text)
    if match is None:
        raise WorkspaceParseError("缺少 <workspace_update>...</workspace_update> 标签")

    raw_json = _CODE_FENCE_RE.sub("", match.group(1).strip()).strip()
    try:
        proposal = WorkspaceUpdateProposal.model_validate_json(raw_json)
    except Exception as exc:
        raise WorkspaceParseError(f"JSON 校验失败: {exc}") from exc

    reply_text = (raw_text[: match.start()] + raw_text[match.end() :]).strip()
    if not reply_text:
        reply_text = "嗯，我记下了。"
    return proposal, reply_text


def sanitize_fallback_reply(raw_text: str) -> str:
    """XML 重试仍失败时的安全降级清洗，防止半截 XML 标签泄露给用户。"""
    cleaned = re.sub(r"</?workspace_update[^>]*>", "", raw_text, flags=re.IGNORECASE).strip()
    return cleaned or "嗯，我这边刚刚走神了一下，不过你的话我都记在心里了。"


class BaseLLMAdapter(ABC):
    model_name: str = "unknown"
    temperature: float = 0.3

    @abstractmethod
    def generate(self, ctx: BroadcastContext, *, persona: str = SYSTEM_PERSONA_V153) -> LLMCallResult:
        """同步执行一次模型生成，返回完整 raw_prompt 与 raw_response 供审计回放。"""


ScriptHandler = Callable[[BroadcastContext], str]


@dataclass
class ScriptedMockAdapter(BaseLLMAdapter):
    """
    零 API 成本确定性剧本适配器：
    - 支持按回调剧本动态输出 <workspace_update>（用于 Gate 5 改口覆盖、任务销号测试）；
    - 支持 inject_malformed_once 注入首次格式错误，验证引擎自动携带错误提示重试 1 次恢复。
    """

    model_name: str = "mock-violet-v1.5.1"
    temperature: float = 0.0
    handler: ScriptHandler | None = None
    inject_malformed_once: bool = False
    call_history: list[BroadcastContext] = field(default_factory=list)

    def generate(self, ctx: BroadcastContext, *, persona: str = SYSTEM_PERSONA_V153) -> LLMCallResult:
        self.call_history.append(ctx)
        sys_p, usr_p = build_broadcast_prompt(ctx, persona=persona)
        full_prompt = f"[SYSTEM]\n{sys_p}\n\n[USER]\n{usr_p}"

        if self.inject_malformed_once and ctx.parse_error_feedback is None:
            self.inject_malformed_once = False
            raw_resp = "<workspace_update>{broken_json</workspace_update>嗯，我记下了。"
            return LLMCallResult(
                raw_prompt=full_prompt,
                raw_response=raw_resp,
                model_name=self.model_name,
                temperature=self.temperature,
            )

        if self.handler is not None:
            raw_resp = self.handler(ctx)
        else:
            raw_resp = self._default_response(ctx)

        return LLMCallResult(
            raw_prompt=full_prompt,
            raw_response=raw_resp,
            model_name=self.model_name,
            temperature=self.temperature,
        )

    @staticmethod
    def _default_response(ctx: BroadcastContext) -> str:
        payload = WorkspaceUpdateProposal().model_dump_json()
        if ctx.track == TrackType.ALARM:
            names = "、".join(s.content for s in ctx.slots)
            reply = f"提醒一下，{names} 快到时间了，做完了跟我说一声，我帮你划掉。"
        elif ctx.track == TrackType.BACKGROUND:
            hint = ctx.slots[0].content if ctx.slots else ""
            reply = f"刚理思路的时候顺带想起来，你之前提过「{hint}」，顺口提一句。"
        else:
            reply = f"嗯，收到了：{ctx.user_message or ''}"
        return f"<workspace_update>\n{payload}\n</workspace_update>\n{reply}"


class OpenAICompatAdapter(BaseLLMAdapter):
    """兼容 OpenAI Chat Completions 接口的云端模型适配器（如 ds4.1flash / Qwen）。"""

    def __init__(
        self,
        *,
        base_url: str | None = None,
        api_key: str | None = None,
        model_name: str = "deepseek-chat",
        temperature: float = 0.3,
        timeout_sec: float = 30.0,
    ) -> None:
        self.base_url = (base_url or os.getenv("GNW_LLM_BASE_URL") or "https://api.deepseek.com/v1").rstrip("/")
        self.api_key = api_key or os.getenv("GNW_LLM_API_KEY") or ""
        self.model_name = model_name
        self.temperature = temperature
        self.timeout_sec = timeout_sec

    def generate(self, ctx: BroadcastContext, *, persona: str = SYSTEM_PERSONA_V153) -> LLMCallResult:
        if not self.api_key:
            raise RuntimeError("未配置 GNW_LLM_API_KEY，无法调用 OpenAICompatAdapter")

        sys_p, usr_p = build_broadcast_prompt(ctx, persona=persona)
        full_prompt = f"[SYSTEM]\n{sys_p}\n\n[USER]\n{usr_p}"
        payload: dict[str, Any] = {
            "model": self.model_name,
            "temperature": self.temperature,
            "messages": [
                {"role": "system", "content": sys_p},
                {"role": "user", "content": usr_p},
            ],
        }
        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
        }
        with httpx.Client(timeout=self.timeout_sec) as client:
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