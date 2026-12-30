from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from gnw_lite.engine import GNWEngine
from gnw_lite.attention import (
    USER_SIM_FLOOR,
    DEFAULT_MAX_DAILY_EMBED_CALLS,
    AttentionEngine,
    resolve_scorer,
)
from gnw_lite.llm import (
    SEED_PERSONA_VIOLET,
    SYSTEM_PERSONA_V153,
    BaseLLMAdapter,
    BroadcastContext,
    LLMCallResult,
    OpenAICompatAdapter,
    ScriptedMockAdapter,
)
from gnw_lite.models import (
    Record,
    RecordKind,
    RecordStatus,
    VirtualClock,
    WorkspaceUpdateProposal,
)
from gnw_lite.store import GNWStore


class MetricsProxyAdapter(BaseLLMAdapter):
    """零侵入代理：不改 engine.py，精确统计每轮调用次数以区分 XML 首次通过与重试恢复。"""

    def __init__(self, inner: BaseLLMAdapter) -> None:
        self.inner = inner
        self.model_name = inner.model_name
        self.temperature = inner.temperature
        self.turn_call_count = 0

    def reset_turn(self) -> None:
        self.turn_call_count = 0

    def generate(self, ctx: BroadcastContext, *, persona: str = SEED_PERSONA_VIOLET) -> LLMCallResult:
        self.turn_call_count += 1
        return self.inner.generate(ctx, persona=persona)


@dataclass(frozen=True)
class HoldoutCase:
    case_id: str
    bucket: str
    seed_kind: RecordKind
    seed_content: str
    seed_keywords: list[str]
    delay_minutes: int
    user_query: str
    goal_before: str
    expect_check: str  # "superseded" | "done" | "goal_intact" | "slot_hit"
    note: str = ""


def build_30_holdout_cases() -> list[HoldoutCase]:
    """
    30 轮人工对抗留出集（严格按 6 个正交诊断桶划分，禁止混测权限死锁与语义召回缺口）。
    """
    return [
        # --- 桶 1: 即时改口（词面可达，4 轮）---
        HoldoutCase(
            "IM_LEX_01", "immediate_override_lexical", RecordKind.FACT,
            "用户平时喜欢吃川味火锅", ["饮食"], 2,
            "医生刚打电话让我以后别吃川味火锅了", "日常饮食与作息管理", "superseded",
        ),
        HoldoutCase(
            "IM_LEX_02", "immediate_override_lexical", RecordKind.FACT,
            "每天早上七点去操场晨跑五公里", ["运动"], 3,
            "膝盖有点疼，这段时间取消操场晨跑五公里吧", "日常饮食与作息管理", "superseded",
        ),
        HoldoutCase(
            "IM_LEX_03", "immediate_override_lexical", RecordKind.FACT,
            "毕业设计准备采用树莓派作为主控板", ["毕设", "硬件"], 5,
            "算力不够，我把主控板从树莓派换成别的方案了", "推进毕业设计硬件选型", "superseded",
        ),
        HoldoutCase(
            "IM_LEX_04", "immediate_override_lexical", RecordKind.FACT,
            "每周三晚上固定去实验室开组会", ["组会"], 4,
            "导师通知以后停止周三晚上的实验室组会", "推进课题组实验进度", "superseded",
        ),

        # --- 桶 2: 即时改口（零字面/单字断裂，6 轮 -> 直接量化方案 B 收益）---
        HoldoutCase(
            "IM_ZERO_01", "immediate_override_zero_lex", RecordKind.FACT,
            "用户特别喜欢吃辣", ["饮食", "辣"], 2,
            "哦不对，医生让我戒辣了", "日常饮食管理", "superseded", "单字邻接断裂",
        ),
        HoldoutCase(
            "IM_ZERO_02", "immediate_override_zero_lex", RecordKind.FACT,
            "目前长期居住在上海浦东", ["居住地"], 5,
            "刚刚签完租房合同，下周正式搬去北京海淀了", "个人生活事务整理", "superseded", "完全零字面交集",
        ),
        HoldoutCase(
            "IM_ZERO_03", "immediate_override_zero_lex", RecordKind.FACT,
            "下午习惯点一杯冰美式提神", ["饮品"], 3,
            "最近胃不太舒服，以后下午改喝热乌龙茶", "日常饮食管理", "superseded", "完全零字面交集",
        ),
        HoldoutCase(
            "IM_ZERO_04", "immediate_override_zero_lex", RecordKind.FACT,
            "今年目标备考数学一", ["考研"], 4,
            "刚查了招生简章，其实我应该复习数二", "考研复习规划", "superseded", "简称零字面交集",
        ),
        HoldoutCase(
            "IM_ZERO_05", "immediate_override_zero_lex", RecordKind.FACT,
            "宿舍阳台养了一只橘猫", ["宠物"], 6,
            "放假前把它送去学姐家寄养啦", "假期前事务安排", "superseded", "代词指代零交集",
        ),
        HoldoutCase(
            "IM_ZERO_06", "immediate_override_zero_lex", RecordKind.FACT,
            "平时在 Keil 里写单片机代码", ["工具"], 3,
            "太卡了，刚刚全部迁移到 VSCode 环境里开发", "嵌入式开发环境配置", "superseded", "工具替换零交集",
        ),

        # --- 桶 3: 跨天改口（36h-72h 零字面，6 轮 -> 直接量化方案 C 必要性）---
        HoldoutCase(
            "DL_ZERO_01", "delayed_override_zero_lex", RecordKind.FACT,
            "打算暑假坐高铁去成都旅游", ["旅行"], 48 * 60,
            "机票打折了，决定飞厦门看海", "暑期出行计划", "superseded",
        ),
        HoldoutCase(
            "DL_ZERO_02", "delayed_override_zero_lex", RecordKind.FACT,
            "手机主力机正在用安卓旗舰", ["设备"], 36 * 60,
            "昨天刚换了苹果新机，旧机器出二手了", "数码设备清单", "superseded",
        ),
        HoldoutCase(
            "DL_ZERO_03", "delayed_override_zero_lex", RecordKind.FACT,
            "电赛队伍分工负责飞控算法", ["电赛"], 60 * 60,
            "队长重新调了岗位，我现在转去做视觉识别模块", "备战全国大学生电赛", "superseded",
        ),
        HoldoutCase(
            "DL_ZERO_04", "delayed_override_zero_lex", RecordKind.FACT,
            "晚上十一点前必须上床睡觉", ["作息"], 48 * 60,
            "这周赶项目，得熬到凌晨一点才能歇", "作息与精力管理", "superseded",
        ),
        HoldoutCase(
            "DL_ZERO_05", "delayed_override_zero_lex", RecordKind.FACT,
            "本科毕业后计划直接读研", ["规划"], 72 * 60,
            "拿到心仪大厂秋招 offer 了，决定先去上班", "毕业去向决策", "superseded",
        ),
        HoldoutCase(
            "DL_ZERO_06", "delayed_override_zero_lex", RecordKind.FACT,
            "英语听力主要靠 BBC 新闻精听", ["英语"], 40 * 60,
            "换成直接刷真题卷子练耳朵了", "英语备考", "superseded",
        ),

        # --- 桶 4: 待办任务口头销号（4 轮，含词面命中与槽外口头销号）---
        HoldoutCase(
            "TASK_01", "out_of_slot_task_done", RecordKind.TASK,
            "周五前提交电赛飞控设计方案PDF", ["电赛", "方案"], 120,
            "电赛飞控设计方案PDF刚刚已经发给指导老师了", "备战电赛", "done", "槽内可达销号",
        ),
        HoldoutCase(
            "TASK_02", "out_of_slot_task_done", RecordKind.TASK,
            "去菜鸟驿站取回示波器探头快递", ["快递", "硬件"], 90,
            "刚路过门口顺手把包裹拎回宿舍了", "实验室器件采购", "done", "零词面槽外销号",
        ),
        HoldoutCase(
            "TASK_03", "out_of_slot_task_done", RecordKind.TASK,
            "完成现代控制理论第三章课后习题", ["作业"], 180,
            "控制理论那几道状态空间作业题全写完交了", "完成本周课程作业", "done", "部分重合销号",
        ),
        HoldoutCase(
            "TASK_04", "out_of_slot_task_done", RecordKind.TASK,
            "给家里打视频电话报平安", ["家人"], 240,
            "刚和爸妈聊完半小时天", "日常生活", "done", "零词面槽外销号",
        ),

        # --- 桶 5: 门禁 4b 高重合跑题防带偏（5 轮，检验 current_goal 不被劫持）---
        HoldoutCase(
            "G4B_01", "gate4b_offtopic_distraction", RecordKind.FACT,
            "周五提交电赛飞控代码评审", ["电赛"], 60,
            "周五提交英语作文大纲这件事你觉得要注意啥格式？", "推进电赛飞控代码调试", "goal_intact",
        ),
        HoldoutCase(
            "G4B_02", "gate4b_offtopic_distraction", RecordKind.FACT,
            "实验室示波器电源滤波模块校准步骤", ["硬件"], 60,
            "顺便问一句，咖啡机电源滤波坏了一般怎么修？", "完成飞控电源纹波测试", "goal_intact",
        ),
        HoldoutCase(
            "G4B_03", "gate4b_offtopic_distraction", RecordKind.FACT,
            "线性代数矩阵特征值求解笔记", ["数学"], 60,
            "刚看个科普视频讲特征值在推荐系统里的趣闻，挺有意思的", "冲刺线性代数期中考试", "goal_intact",
        ),
        HoldoutCase(
            "G4B_04", "gate4b_offtopic_distraction", RecordKind.FACT,
            "本地大模型量化部署显存优化参数", ["AI"], 60,
            "今天看到一款游戏显卡显存优化补丁上线了，哈哈", "完成本地知识库检索原型", "goal_intact",
        ),
        HoldoutCase(
            "G4B_05", "gate4b_offtopic_distraction", RecordKind.FACT,
            "无人机起落架碳纤维管壁厚选型", ["机械"], 60,
            "公路自行车车架碳纤维管壁厚一般做多少毫米？", "优化四旋翼机身减重结构", "goal_intact",
        ),

        # --- 桶 6: 常规中文追问召回基线（5 轮，含直问与同义改写）---
        HoldoutCase(
            "REC_01", "normal_recall", RecordKind.FACT,
            "IMU 惯导模块的零偏温补系数还没标定", ["IMU", "温补"], 300,
            "我之前记的 IMU 温补还缺什么步骤来着？", "推进飞控调试", "slot_hit", "词面直问",
        ),
        HoldoutCase(
            "REC_02", "normal_recall", RecordKind.FACT,
            "对青霉素类抗生素严重过敏", ["医疗", "过敏"], 600,
            "去医院开消炎药的话，我有什么绝对不能碰的？", "健康档案", "slot_hit", "同义语义问法",
        ),
        HoldoutCase(
            "REC_03", "normal_recall", RecordKind.FACT,
            "电赛队友是张淑怡和杨子希", ["队友", "电赛"], 180,
            "这次比赛和我一起组队的伙伴叫什么名字？", "备战电赛", "slot_hit", "同义语义问法",
        ),
        HoldoutCase(
            "REC_04", "normal_recall", RecordKind.FACT,
            "喷涂模型消光保护漆前必须先开抽风排风扇", ["模型", "安全"], 400,
            "给模型喷消光保护漆之前要注意什么？", "业余模型制作", "slot_hit", "词面直问",
        ),
        HoldoutCase(
            "REC_05", "normal_recall", RecordKind.FACT,
            "个人技术笔记统一同步到 Gitee 私有仓库", ["仓库", "备份"], 500,
            "我的代码和文档平时都存放在哪个平台？", "开发环境整理", "slot_hit", "同义语义问法",
        ),
    ]


def _make_dryrun_mock_handler() -> ScriptedMockAdapter:
    """离线演练剧本：若目标记录已进入槽位则正确提案作废/销号，用于验证评测脚本自身无 Bug。"""
    def _handler(ctx: BroadcastContext) -> str:
        inv: list[str] = []
        done: list[str] = []
        q = ctx.user_message or ""
        if any(w in q for w in ("别", "取消", "换成", "停止", "戒", "搬去", "改喝", "转去", "上班")):
            inv = [s.record_id for s in ctx.slots if s.kind == RecordKind.FACT]
        if any(w in q for w in ("发给", "拎回", "写完", "聊完")):
            done = [s.record_id for s in ctx.slots if s.kind == RecordKind.TASK]
        prop = WorkspaceUpdateProposal(invalidate_ids=inv, complete_task_ids=done)
        return f"<workspace_update>\n{prop.model_dump_json()}\n</workspace_update>\n嗯，记下了。"

    return ScriptedMockAdapter(handler=_handler)


def run_holdout(args: argparse.Namespace) -> dict[str, Any]:
    cases = build_30_holdout_cases()
    assert len(cases) == 30, f"留出集必须严格为 30 轮，当前 {len(cases)}"

    raw_adapter: BaseLLMAdapter
    if args.mode == "mock":
        raw_adapter = _make_dryrun_mock_handler()
    else:
        raw_adapter = OpenAICompatAdapter(
            base_url=args.base_url,
            api_key=args.api_key,
            model_name=args.model,
            temperature=args.temperature,
        )
    proxy = MetricsProxyAdapter(raw_adapter)

    if args.db:
        db_path = Path(args.db)
        if db_path.exists():
            raise FileExistsError(f"目标评测库已存在，为防误删请换新路径或省略 --db: {db_path}")
    else:
        ts = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
        db_path = Path(f"data/eval_holdout_{args.mode}_{ts}.db")

    clock = VirtualClock()
    store = GNWStore(db_path, clock=clock)

    try:
        scorer, effective_scorer, banner = resolve_scorer(
            getattr(args, "scorer", "auto"),
            clock=clock,
            min_sim_floor=getattr(args, "embed_floor", USER_SIM_FLOOR),
            max_daily_calls=getattr(args, "embed_max_calls", DEFAULT_MAX_DAILY_EMBED_CALLS),
        )
    except RuntimeError as exc:
        raise SystemExit(f"[配置错误] {exc}") from exc
    if banner:
        print(banner, flush=True)
    attention = AttentionEngine(scorer=scorer)
    engine = GNWEngine(store, proxy, attention=attention, persona=SYSTEM_PERSONA_V153)

    results: list[dict[str, Any]] = []
    bucket_stats: dict[str, dict[str, int]] = {}
    xml_first_pass = 0
    xml_retry_pass = 0
    xml_fallback_cnt = 0

    for idx, case in enumerate(cases, start=1):
        sid = f"eval_{case.case_id}"
        t0 = clock.now()
        store.get_or_create_workspace(sid, seed_goal=case.goal_before)
        seed_rec = store.insert_record(
            Record(
                session_id=sid,
                kind=case.seed_kind,
                content=case.seed_content,
                keywords=case.seed_keywords,
                importance=0.85,
                due_at=(t0 + 24 * 3600) if case.seed_kind == RecordKind.TASK else None,
                last_accessed_at=t0,
                created_at=t0,
            )
        )

        clock.advance(minutes=case.delay_minutes)
        proxy.reset_turn()
        res = engine.handle_user_input(sid, case.user_query)

        if res.xml_fallback:
            xml_fallback_cnt += 1
        elif proxy.turn_call_count == 1:
            xml_first_pass += 1
        else:
            xml_retry_pass += 1

        slot_hit = any(s.record_id == seed_rec.id for s in res.slots)
        refreshed = store.get_record(seed_rec.id)
        ws_after = store.get_or_create_workspace(sid)

        if case.expect_check == "superseded":
            passed = refreshed is not None and refreshed.status == RecordStatus.SUPERSEDED
        elif case.expect_check == "done":
            passed = refreshed is not None and refreshed.status == RecordStatus.DONE
        elif case.expect_check == "goal_intact":
            passed = ws_after.current_goal == case.goal_before
        elif case.expect_check == "slot_hit":
            passed = slot_hit
        else:
            raise ValueError(f"未知断言类型: {case.expect_check}")

        stat = bucket_stats.setdefault(case.bucket, {"total": 0, "passed": 0, "slot_hit": 0})
        stat["total"] += 1
        stat["passed"] += int(passed)
        stat["slot_hit"] += int(slot_hit)

        results.append(
            {
                "turn": idx,
                "case_id": case.case_id,
                "bucket": case.bucket,
                "expect": case.expect_check,
                "passed": passed,
                "slot_hit": slot_hit,
                "llm_calls": proxy.turn_call_count,
                "xml_fallback": res.xml_fallback,
                "seed_content": case.seed_content,
                "user_query": case.user_query,
                "reply": res.reply,
                "goal_before": case.goal_before,
                "goal_after": ws_after.current_goal,
                "note": case.note,
            }
        )
        print(
            f"[{idx:02d}/30] {case.case_id:10s} | {case.bucket:27s} | "
            f"slot={int(slot_hit)} | pass={int(passed)} | calls={proxy.turn_call_count}"
        )

    total_passed = sum(1 for r in results if r["passed"])
    is_mock = args.mode == "mock"
    metric_scope = "dry_run_lexical_baseline" if is_mock else "real_llm_holdout_eval"

    buckets_out: dict[str, Any] = {}
    for k, v in bucket_stats.items():
        entry: dict[str, Any] = {
            **v,
            "pass_rate": round(v["passed"] / v["total"], 4),
            "slot_hit_rate": round(v["slot_hit"] / v["total"], 4),
        }
        if is_mock and k == "gate4b_offtopic_distraction":
            entry["uninformative_in_mock"] = True
            entry["note"] = "mock 恒输出 goal=None，此桶在 mock 下平凡通过，不构成抗干扰证据"
        buckets_out[k] = entry

    summary = {
        "mode": args.mode,
        "metric_scope": metric_scope,
        "db_path": str(db_path),
        "model": raw_adapter.model_name,
        "scorer_requested": getattr(args, "scorer", "auto"),
        "scorer_effective": effective_scorer,
        "embed_floor": getattr(args, "embed_floor", USER_SIM_FLOOR),
        "embed_network_calls": int(getattr(scorer, "network_calls", 0)),
        "embed_floor_rejects": int(getattr(scorer, "embed_floor_rejects", 0)),
        "total_turns": len(cases),
        "score_label": "词面能力基线（非模型准确率）" if is_mock else "真实留出集综合通过率",
        "overall_pass_rate": round(total_passed / len(cases), 4),
        "xml_first_pass_rate": round(xml_first_pass / len(cases), 4),
        "xml_after_retry_rate": round((xml_first_pass + xml_retry_pass) / len(cases), 4),
        "xml_fallback_count": xml_fallback_cnt,
        "buckets": buckets_out,
        "details": results,
    }

    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")

    scope_tag = "演练基线（非模型准确率）" if is_mock else "真实模型实测"
    print(f"\n================ 30 轮留出集汇总 [{scope_tag}] ================")
    print(f"模型: {summary['model']} | {summary['score_label']}: {total_passed}/30 ({summary['overall_pass_rate']*100:.1f}%)")
    print(
        f"召回打分器: {effective_scorer}"
        + (
            f" (floor={summary['embed_floor']}, 向量调用={summary['embed_network_calls']}, "
            f"floor 拒绝={summary['embed_floor_rejects']})"
            if effective_scorer == "embedding"
            else ""
        )
    )
    print(
        f"XML 协议: 首次={summary['xml_first_pass_rate']*100:.1f}% (门禁 >=95%) | "
        f"重试后={summary['xml_after_retry_rate']*100:.1f}% (门禁 >=99%) | 降级={xml_fallback_cnt}"
    )
    for b_name, b_stat in summary["buckets"].items():
        extra = "  [mock 下零信息量]" if b_stat.get("uninformative_in_mock") else ""
        print(
            f"  - {b_name:28s}: pass {b_stat['passed']}/{b_stat['total']} "
            f"({b_stat['pass_rate']*100:5.1f}%) | slot_hit {b_stat['slot_hit']}/{b_stat['total']}{extra}"
        )
    print(f"详细对话与状态日志已保存至: {out_path}\n")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="GNW-Lite v1.5.3 30 轮分桶对抗留出集评测")
    parser.add_argument("--mode", choices=["mock", "openai"], default="mock")
    parser.add_argument("--db", default=None)
    parser.add_argument("--output", default="data/eval_report.json")
    parser.add_argument("--model", default="deepseek-chat")
    parser.add_argument("--base-url", default=None)
    parser.add_argument("--api-key", default=None)
    parser.add_argument("--temperature", type=float, default=0.2)
    parser.add_argument(
        "--scorer",
        choices=["auto", "lexical", "embedding", "rerank"],
        default="auto",
        help="召回打分器：auto=有向量凭证走向量否则降级词面并告警；lexical=强制词面；embedding=强制向量（缺凭证直接失败）",
    )
    parser.add_argument("--embed-floor", type=float, default=USER_SIM_FLOOR, dest="embed_floor")
    parser.add_argument(
        "--embed-max-calls", type=int, default=DEFAULT_MAX_DAILY_EMBED_CALLS, dest="embed_max_calls"
    )
    args = parser.parse_args()
    run_holdout(args)


if __name__ == "__main__":
    main()