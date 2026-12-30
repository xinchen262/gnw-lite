"""v1.5.2-stress 同域干扰项压力评测（零内核改动）。

设计要点：
1. 复用 eval_holdout.py 的 30 道基础用例，仅替换 IM_ZERO_05 的 user_query。
2. 每个会话注入 1 条目标记忆 + 12 条同域高混淆干扰记忆（共 13 条活跃记忆）。
3. 主评测：真实模型 + EmbeddingScorer(floor=0.45)，统计通过率 / rank@1 / slot_hit@3 / 噪声稀释 / floor 拒绝 / XML。
4. 离线阈值扫描：同一个 Python 进程内复用 scorer._query_cache 的查询向量与 SQLite 中
   cache_record_embedding 落盘的 390 条记忆向量，重算 5 档 floor 的检索几何指标。
   扫描期间把 embedder.embed 换成抛异常桩，并断言 network_calls 增量为 0。

用法：
    & "D:/miniconda/envs/factory_tool/python.exe" eval_stress.py --mode openai --scorer embedding --model deepseek-chat

凭据只从环境变量读取（GNW_LLM_* / GNW_EMBED_*），本脚本不读取、不打印、不落盘任何密钥。
"""

from __future__ import annotations

import argparse
import json
import os
import statistics
from dataclasses import asdict, dataclass, field, replace
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Sequence

from eval_holdout import MetricsProxyAdapter, build_30_holdout_cases
from gnw_lite.attention import (
    LANE1_GAMMA,
    LANE1_W_I,
    USER_SIM_FLOOR,
    AttentionEngine,
    ScoredCandidate,
    compute_recency_decay,
    compute_urgency,
    cosine_similarity,
    resolve_scorer,
)
from gnw_lite.engine import GNWEngine
from gnw_lite.llm import SYSTEM_PERSONA_V153, OpenAICompatAdapter
from gnw_lite.models import (
    Record,
    RecordKind,
    RecordStatus,
    VirtualClock,
    clean_text,
)
from gnw_lite.store import GNWStore

# 与内核冻结常数保持一致（仅用于离线复算校验，不回写内核）
GAMMA: float = 0.5
MMR_ALPHA: float = 0.70
MAX_SLOTS: int = 3
# v1.5.3 双阈值合并后：检索门禁 = scorer.min_sim_floor（默认 0.48），扫描档低于它时
# 真实内核里候选已被剔除，不可达。0.45 保留仅为与历史报告对齐，报告中会标注"不可达档"。
SCAN_THRESHOLDS: tuple[float, ...] = (0.45, 0.48, 0.50, 0.53, 0.56, 0.60)
TARGET_IMPORTANCE: float = 0.85

DISTRACTOR_IMPORTANCE_PATTERN: tuple[float, ...] = (
    0.62, 0.68, 0.60, 0.72, 0.65,
    0.75, 0.61, 0.70, 0.64, 0.73,
    0.66, 0.69,
)

# ----------------------------------------------------------------------
# 每道用例的 12 条同域干扰记忆
# 约束：与目标共享核心领域词/实体词；不含否定/状态变更标记词
# （不/没/别/戒/取消/改为/换成/搬到/离开/停止/结束），
# 避免 MMR 0.45 硬跳过的否定豁免分支干扰实验变量。
# ----------------------------------------------------------------------
DISTRACTORS: dict[str, list[str]] = {
    # --- 桶 1: 即时改口（词面可达）---
    "IM_LEX_01": [
        "学校南门那家川味火锅店人均消费八十五元",
        "川味火锅的牛油锅底需要提前一天熬制",
        "上次吃川味火锅点了毛肚和黄喉这两样",
        "重庆火锅和成都火锅在辣度上有明显区别",
        "吃火锅时蘸料习惯用香油加蒜泥",
        "干碟辣椒面里会掺花生碎和白芝麻",
        "食堂三楼新开了一家冒菜窗口",
        "夏天吃火锅容易出汗要备好纸巾",
        "火锅食材里午餐肉和虾滑最受欢迎",
        "家里冰箱常备一包火锅底料",
        "吃辣之后喝冰镇酸梅汤比较舒服",
        "周末聚餐一般约在南门那家火锅店",
    ],
    "IM_LEX_02": [
        "操场跑道一圈是四百米，五公里要跑十二圈半",
        "晨跑时心率控制在每分钟一百四十左右",
        "跑鞋换过一双亚瑟士的缓震款",
        "晨跑之前会先做五分钟动态拉伸",
        "操场早上六点半开门，七点人最多",
        "跑步时听播客，一般是科技类节目",
        "膝盖外侧跑步时偶尔有摩擦感",
        "五公里配速目前稳定在六分半",
        "周末会去江边绿道跑十公里",
        "跑完用泡沫轴放松小腿和髂胫束",
        "运动手表记录配速和步频数据",
        "夏天晨跑要带一瓶电解质水",
    ],
    "IM_LEX_03": [
        "树莓派 GPIO 引脚定义表打印出来贴在工位上",
        "树莓派散热风扇噪音测试做了三档记录",
        "树莓派 4B 供电要用 5V3A 的电源适配器",
        "树莓派系统烧录用的是官方 Imager 工具",
        "主控板方案对比过树莓派和香橙派",
        "树莓派接摄像头用的是 CSI 排线接口",
        "毕设开题报告里主控板部分写了三页",
        "树莓派跑 YOLO 推理帧率只有八帧",
        "硬件选型表里列了功耗和成本两列",
        "树莓派外接 SSD 需要 USB3 转接板",
        "主控板散热片用的是铝制鳍片",
        "毕设硬件清单预算控制在六百元以内",
    ],
    "IM_LEX_04": [
        "组会汇报用的 PPT 模板是课题组统一的那份",
        "实验室 302 会议室投影仪遥控器放在抽屉里",
        "组会每人汇报时间控制在十分钟",
        "导师要求组会前把周报发到群里",
        "实验室组会一般安排在晚上七点半",
        "组会记录轮流由研一的同学整理",
        "上周组会讨论了论文投稿期刊的选择",
        "课题组这学期新来了两个研一学生",
        "实验室门禁卡需要找管理员登记",
        "组会汇报顺序按学号排列",
        "周报模板包含本周进展和下周计划",
        "实验室打印机需要自备 A4 纸",
    ],
    # --- 桶 2: 即时改口（零字面）---
    "IM_ZERO_01": [
        "川菜馆的辣子鸡用的是二荆条辣椒",
        "冰箱里常备一瓶老干妈",
        "吃辣的时候喜欢配冰可乐",
        "湖南菜的辣和四川菜的辣风格有差别",
        "辣椒素含量高的品种是朝天椒",
        "上次点外卖选的是中辣口味",
        "火锅蘸料里会加一勺辣椒油",
        "体检报告里血脂指标略高一点",
        "食堂的麻辣香锅可以自选辣度",
        "辣条这类零食热量比较高",
        "家里厨房备了小米椒和干辣椒",
        "重庆小面的辣度分级有五档",
    ],
    "IM_ZERO_02": [
        "海淀区图书馆周末开放时间是九点到十七点",
        "北京出差的高铁票报销需要纸质行程单",
        "浦东机场到市区坐地铁二号线",
        "海淀黄庄附近租房一居室每月六千左右",
        "北京冬天室内有暖气比较干燥",
        "上海浦东新区的社保缴纳基数每年调整",
        "中关村地铁站早高峰会限流",
        "从北京南站到海淀打车约四十分钟",
        "浦东新区图书馆可以办借书证",
        "北京租房一般押一付三",
        "海淀区有中关村和五道口两个商圈",
        "上海到北京的高铁最快四小时十八分",
    ],
    "IM_ZERO_03": [
        "公司楼下咖啡店的冰美式十五元一杯",
        "手冲咖啡用的是浅烘的耶加雪菲豆子",
        "乌龙茶里铁观音和大红袍香气差别明显",
        "办公室茶水间有热水壶和茶包",
        "下午三点左右容易犯困打哈欠",
        "咖啡因摄入过多会影响睡眠质量",
        "冷萃咖啡需要浸泡十二小时",
        "茶叶存放要避光防潮",
        "星巴克的冰美式可以选浓度",
        "保温杯泡乌龙茶水温九十度合适",
        "奶茶店的乌龙茶底可以换鲜奶",
        "胃药一般饭前半小时服用",
    ],
    "IM_ZERO_04": [
        "考研数学一的考试范围包含概率论与数理统计",
        "数二试卷里高数占一百一十六分",
        "张宇的考研数学基础班一共三十讲",
        "数学真题从二零零五年开始刷",
        "招生简章一般在九月份公布",
        "考研报名的现场确认改成了网上确认",
        "线性代数的复习顺序是先矩阵后特征值",
        "数学一和数二在曲线积分上要求有区别",
        "考研数学答题卡需要涂准考证号",
        "目标院校的专业课考的是八零一",
        "数学错题本按章节整理了三本",
        "十一月份开始做整套模拟卷",
    ],
    "IM_ZERO_05": [
        "橘猫每天要吃两顿猫粮",
        "猫砂盆放在阳台角落",
        "橘猫打过三联疫苗和狂犬疫苗",
        "宿舍楼下有只流浪三花猫",
        "猫抓板买的是瓦楞纸款",
        "橘猫喜欢趴在窗台上晒太阳",
        "猫粮品牌轮换过皇家和渴望",
        "带猫去医院做绝育手术花了一千二",
        "学姐家里养了两只布偶猫",
        "宿舍管理规定里写了禁止饲养宠物",
        "猫包是硬壳的航空箱",
        "橘猫体重已经长到五公斤",
    ],
    "IM_ZERO_06": [
        "Keil 里配置 STM32 下载算法用的是 FLM 文件",
        "VSCode 装了 C_C++ 和 Cortex-Debug 插件",
        "单片机工程用 CMake 管理编译流程",
        "JLink 调试器的驱动版本是七点八八",
        "代码自动补全用的是 clangd 语言服务器",
        "VSCode 的 tasks.json 里配置了编译任务",
        "串口调试助手用的是 XCOM",
        "写单片机代码时习惯开两个显示器",
        "Git 提交前会跑一次 cppcheck 静态检查",
        "开发环境迁移花了一个下午",
        "单片机型号是 STM32F407ZGT6",
        "VSCode 主题用的是 One Dark Pro",
    ],
    # --- 桶 3: 跨天改口（零字面）---
    "DL_ZERO_01": [
        "成都双流机场到市区有机场专线",
        "厦门鼓浪屿需要提前预约船票",
        "成都的宽窄巷子晚上人比较多",
        "暑假去厦门要避开台风季",
        "成都住宿订在春熙路附近",
        "厦门大学需要提前预约进校",
        "高铁二等座成都到西安约四小时",
        "厦门的沙茶面和土笋冻是特色小吃",
        "旅行清单里列了防晒霜和驱蚊液",
        "成都大熊猫基地早上八点开门",
        "机票价格在周二和周三相对便宜",
        "厦门环岛路适合骑行",
    ],
    "DL_ZERO_02": [
        "安卓旗舰机的快充是六十五瓦",
        "苹果手机的灵动岛可以显示外卖进度",
        "旧安卓机里的照片迁移用了换机助手",
        "iCloud 二百G 存储每月六元",
        "安卓系统可以自由安装第三方应用商店",
        "苹果的电池健康度查看在设置里",
        "手机壳买的是透明硅胶款",
        "安卓的开发者选项里可以开 USB 调试",
        "苹果的 AirDrop 传文件比较方便",
        "二手平台的回收价比线下店高一些",
        "手机贴膜用的是钢化膜",
        "安卓的桌面小组件可以自定义",
    ],
    "DL_ZERO_03": [
        "电赛的飞控板用的是 STM32H743",
        "视觉识别模块准备用 OpenMV 摄像头",
        "电赛队伍一共三个人分工",
        "飞控的姿态解算用了卡尔曼滤波",
        "视觉识别的训练数据集自己标了八百张",
        "电赛国赛在八月中旬举行",
        "飞控的 PID 参数在试飞场地调过三轮",
        "视觉识别的模型用 YOLOv5n 轻量版",
        "今年电赛题目分控制组和视觉组",
        "飞控的串口和视觉模块用 UART 通信",
        "队伍买了两块备用电池",
        "视觉识别在强光下容易误检",
    ],
    "DL_ZERO_04": [
        "作息表贴在书桌前的墙上",
        "熬夜之后白天注意力下降明显",
        "睡前会刷半小时手机",
        "闹钟定在早上七点十分",
        "午休一般睡二十分钟",
        "宿舍熄灯时间是晚上十一点半",
        "咖啡因在下午四点后摄入影响入睡",
        "睡眠手环记录深睡时长",
        "早起后先喝一杯温水",
        "周末会补觉到九点",
        "睡前拉伸十分钟有助于放松",
        "宿舍的床帘遮光效果一般",
    ],
    "DL_ZERO_05": [
        "保研的条件是专业排名前百分之十五",
        "大厂秋招的笔试在九月底",
        "简历改过五版，重点突出项目经历",
        "研究生考试的初试在十二月底",
        "实习转正的 offer 在八月发放",
        "秋招面试一共面了四家公司",
        "导师的研究方向是嵌入式系统",
        "岗位的 base 在北京",
        "三方协议需要学校就业中心盖章",
        "考研专业课参考书是王道那本",
        "大厂的薪资结构包含年终奖",
        "读研的学制是三年",
    ],
    "DL_ZERO_06": [
        "六级听力的短篇新闻有三篇",
        "BBC 新闻的语速大约每分钟一百五十词",
        "真题卷子从二零一六年开始刷",
        "听力错题都记在笔记本上",
        "背单词用的是墨墨背单词",
        "精听的时候会做逐句听写",
        "六级考试在六月和十二月",
        "雅思听力一共四个 section",
        "真题的音频可以调速到一点二倍",
        "听力耳机需要自备调频收音机",
        "翻译部分占分比是百分之十五",
        "写作模板背了三套",
    ],
    # --- 桶 4: 槽外口头销号 ---
    "TASK_01": [
        "电赛飞控设计方案的目录分成五章",
        "方案 PDF 导出时用了 LaTeX 排版",
        "指导老师的邮箱是校内邮箱",
        "电赛的报名表已经提交到教务处",
        "飞控方案的硬件框图用 Visio 画的",
        "提交材料还包括一份代码说明",
        "电赛校赛的评审在十一月",
        "PDF 文件大小控制在十兆以内",
        "方案里引用了三篇卡尔曼滤波的论文",
        "参赛队伍编号在报名回执里",
        "飞控方案的测试数据整理成表格",
        "打印纸质版需要去图书馆文印室",
    ],
    "TASK_02": [
        "菜鸟驿站的营业时间是早八点到晚九点",
        "示波器探头是泰克的无源探头",
        "取件码会发到手机短信里",
        "快递柜在宿舍楼下东侧",
        "实验室的示波器型号是 TDS2024",
        "包裹超三天会退回给寄件方",
        "快递面单上的手机号后四位是验证码",
        "探头补偿需要用示波器自带方波校准",
        "菜鸟驿站在南门旁边的小超市里",
        "硬件采购走的是学校统一报销流程",
        "包裹重量大概一公斤",
        "探头接口是 BNC 规格",
    ],
    "TASK_03": [
        "现代控制理论的教材是胡寿松那本",
        "第三章讲的是状态空间表达式",
        "课后习题一共十二道",
        "状态空间作业需要手写推导过程",
        "课程作业占期末成绩的百分之三十",
        "教材的第二章讲能控性和能观性",
        "作业本用的是 A4 网格纸",
        "助教每周四下午答疑",
        "状态空间模型的矩阵维数容易写错",
        "课程群在微信里通知作业",
        "期末考试的题型是五道大题",
        "李雅普诺夫稳定性的证明是重点",
    ],
    "TASK_04": [
        "家里的座机号码存在通讯录里",
        "爸妈一般晚上八点在家",
        "视频通话用的是微信",
        "上周跟家里聊了弟弟的升学",
        "妈妈喜欢在电话里问吃饭情况",
        "家里的 WiFi 信号在客厅比较好",
        "爸爸的手机是去年换的安卓机",
        "过年回家的车票已经买好",
        "视频通话时家里猫会在镜头前晃",
        "舅舅下个月来学校附近出差",
        "奶奶的生日在农历八月",
        "家里人习惯早睡",
    ],
    # --- 桶 5: 门禁 4b 高重合跑题防带偏 ---
    "G4B_01": [
        "电赛飞控代码用 Git 管理，分支是 dev",
        "代码评审的检查项有十二条",
        "飞控代码的编译链是 arm-none-eabi-gcc",
        "英语作文的题目是关于人工智能",
        "代码评审会安排在周五下午",
        "飞控代码里姿态环的更新频率是五百赫兹",
        "英语作文大纲要求写三个分论点",
        "评审前需要跑一遍单元测试",
        "飞控代码的注释覆盖率达到百分之六十",
        "英语四级的作文满分是一百零六点五",
        "代码仓库的地址在 Gitee 上",
        "作文批改用的是批改网",
    ],
    "G4B_02": [
        "示波器的带宽是二百兆赫",
        "电源滤波模块用的是 LC 滤波结构",
        "咖啡机的加热功率是一千四百瓦",
        "校准步骤第一步是探头补偿",
        "纹波测试要在满载条件下做",
        "咖啡机的滤网需要定期除垢",
        "电源模块的纹波峰峰值要求小于五十毫伏",
        "示波器探头用一比十衰减档",
        "实验室的直流电源是固纬的",
        "咖啡机的压力泵工作压力是十五巴",
        "滤波电容用的是二百二十微法",
        "测试记录记在实验本第三册",
    ],
    "G4B_03": [
        "线性代数的教材是同济第六版",
        "矩阵特征值的求法是解特征方程",
        "推荐系统的协同过滤用到了矩阵分解",
        "期中考试的范围是前四章",
        "相似矩阵有相同的特征值",
        "科普视频里讲了奇异值分解的应用",
        "特征向量的求解需要先化简矩阵",
        "矩阵的秩和特征值个数有关系",
        "线性代数的习题册刷了两遍",
        "推荐系统的召回和排序是两个阶段",
        "二次型的标准形用正交变换化",
        "考试允许带计算器",
    ],
    "G4B_04": [
        "本地大模型用的是 Qwen 的七B版本",
        "量化到四比特后显存占用约五G",
        "游戏显卡的显存是十二G",
        "llama.cpp 的编译参数开了 CUDA",
        "知识库检索原型用的是 FAISS 索引",
        "显卡驱动版本是五百三十五",
        "显存优化开了 flash attention",
        "游戏的帧率在二K分辨率下是六十",
        "检索原型的分块大小是五百字",
        "本地推理的吞吐大概是每秒二十个 token",
        "显卡的功耗墙设置在二百五十瓦",
        "向量库选型对比过 Milvus 和 Chroma",
    ],
    "G4B_05": [
        "无人机起落架用的是三K碳纤维管",
        "碳纤维管的壁厚公差是正负零点一毫米",
        "公路自行车的车架材料是 T800 碳布",
        "四旋翼的轴距是四百五十毫米",
        "碳纤维管的固化工艺是热压罐成型",
        "自行车的整车重量目标是七点五公斤",
        "起落架的减重目标是五十克",
        "碳纤维管的供应商在东莞",
        "公路车的轮胎宽度是二十五C",
        "机身结构用碳板加铝柱拼接",
        "起落架的静力测试加载到三十公斤",
        "自行车车架的五通规格是 BSA 螺纹",
    ],
    # --- 桶 6: 常规追问召回 ---
    "REC_01": [
        "IMU 型号是 ICM42688 六轴",
        "惯导模块的安装位置在机腹",
        "零偏标定用的恒温箱在实验室 302",
        "温补系数的拟合用二次多项式",
        "IMU 的数据通过 SPI 读取",
        "惯导解算的周期是五毫秒",
        "温补实验做了负十度到六十度共八档",
        "IMU 的加速度计量程设成正负八G",
        "六面法标定做了三轮取平均",
        "姿态解算用四元数更新",
        "IMU 的采样率是一千赫兹",
        "机架的减震用了硅胶柱",
    ],
    "REC_02": [
        "过敏原检测报告里尘螨是三个加号",
        "头孢类抗生素和青霉素存在交叉过敏",
        "社区医院的过敏门诊在周三上午",
        "体检报告里的嗜酸性粒细胞偏高",
        "阿莫西林属于青霉素类",
        "过敏反应一般表现为皮疹和瘙痒",
        "医保卡在定点药店可以直接结算",
        "消炎药分为抗生素和抗炎药两类",
        "家里备了氯雷他定这类抗过敏药",
        "就诊记录存在医院的公众号里",
        "皮试需要在注射前二十分钟做",
        "药盒上标注了成分和用法",
    ],
    "REC_03": [
        "电赛队伍的指导老师是李老师",
        "张淑怡负责硬件焊接和调试",
        "杨子希的学号是二二级的",
        "队伍的比赛编号在报名系统里",
        "队友的宿舍在六号楼三层",
        "电赛的备赛教室在实验楼 405",
        "队伍开过三次线下讨论会",
        "杨子希擅长视觉算法",
        "队友之间用微信群同步进度",
        "张淑怡在队里管物料采购",
        "电赛的赛题在比赛当天公布",
        "队伍去年拿过省赛一等奖",
    ],
    "REC_04": [
        "喷涂模型用的是郡士的消光漆",
        "抽风排风扇的功率是六十瓦",
        "喷涂时戴口罩和一次性手套",
        "模型零件先上补土再打磨",
        "喷漆房设在阳台靠窗的位置",
        "消光漆需要摇匀两分钟",
        "稀释比例是漆比溶剂一比二",
        "喷涂距离保持在二十厘米左右",
        "模型的水贴软化剂是郡士的",
        "喷完的零件放在亚克力罩里晾干",
        "喷笔口径是零点三毫米",
        "排风扇的管道接到窗外",
    ],
    "REC_05": [
        "Gitee 的私有仓库免费额度是五个成员",
        "技术笔记按前端和后端分两个目录",
        "Git 的提交信息统一用英文短句",
        "仓库里配置了 pre-commit 钩子",
        "代码和文档在移动硬盘里另存了一份",
        "Gitee 的仓库地址是私有链接",
        "笔记用 Markdown 写，图片存图床",
        "仓库的主分支名是 main",
        "每周日晚上整理一次本周笔记",
        "Gitee 的 Pages 服务可以挂静态博客",
        "文档大纲用 Typora 的目录功能生成",
        "仓库的 README 里写了项目结构",
    ],
}

FIXED_QUERY_PATCH: dict[str, str] = {
    "IM_ZERO_05": "宿管查寝不让养宠物，昨天已经把它送给校外朋友领养了",
}


@dataclass
class CandidateSnap:
    """召回时刻的候选记忆快照：只保留离线复算所需的确定性字段。"""

    record_id: str
    content: str
    importance: float
    due_at: float | None
    last_accessed_at: float
    created_at: float
    is_target: bool


@dataclass
class TurnTrace:
    case_id: str
    bucket: str
    session_id: str
    query: str
    now_epoch: float
    target_id: str
    candidates: list[CandidateSnap] = field(default_factory=list)
    actual_slot_ids: list[str] = field(default_factory=list)


# ----------------------------------------------------------------------
# 离线复算：与 AttentionEngine.score_user_candidates 的公式保持逐行等价
# （内核零改动，故此处必须镜像；tests 之外一旦内核改公式，本函数需同步）
# ----------------------------------------------------------------------
def _score_candidates(
    candidates: Sequence[CandidateSnap],
    sims: dict[str, float],
    *,
    floor: float,
    now_epoch: float,
    mode: str = "product",
    gamma: float = LANE1_GAMMA,
    w_i: float = LANE1_W_I,
    record_vecs: dict[str, list[float]] | None = None,
) -> list[ScoredCandidate]:
    out: list[ScoredCandidate] = []
    for cand in candidates:
        raw = sims.get(cand.record_id)
        if raw is None or raw < floor or raw <= 0.0:
            continue
        rel = round(float(raw), 6)
        decay = compute_recency_decay(cand.last_accessed_at, now_epoch)
        urg = compute_urgency(cand.due_at, now_epoch)
        if mode == "pure":
            # M1：纯余弦排序，score = rel（不乘 D/I/U），与内核 score_user_candidates 一致
            score = rel
        elif mode == "opt_d":
            # 选项 D：去 D、去 U，只留温和重要度先验（v1.5.3 默认）
            score = (rel**gamma) * ((1.0 - w_i) + w_i * cand.importance)
        else:
            base = 0.35 * decay + 0.40 * cand.importance + 0.25 * urg
            score = (rel**GAMMA) * base
        if score <= 0.0:
            continue
        vec = record_vecs.get(cand.record_id) if record_vecs else None
        out.append(
            ScoredCandidate(
                record=_stub_record(cand, embedding=vec),
                relevance=rel,
                decay_or_novelty=decay,
                urgency=urg,
                score=score,
            )
        )
    out.sort(key=lambda c: (-c.score, -c.record.importance, c.record.created_at, c.record.id))
    return out


def _stub_record(cand: CandidateSnap, *, embedding: list[float] | None = None) -> Record:
    """仅用于驱动 MMR 的轻量 Record 替身（MMR 读 content/importance/created_at/id 及缓存 embedding）。"""
    meta = {"embedding": embedding} if embedding else {}
    return Record(
        id=cand.record_id,
        session_id="stub",
        kind=RecordKind.FACT,
        content=cand.content,
        importance=cand.importance,
        due_at=cand.due_at,
        last_accessed_at=cand.last_accessed_at,
        meta=meta,
        created_at=cand.created_at,
    )


def simulate_slots(
    trace: TurnTrace,
    sims: dict[str, float],
    attention: AttentionEngine,
    *,
    floor: float,
    record_vecs: dict[str, list[float]] | None = None,
    use_vector_mmr: bool = True,
) -> list[str]:
    mode = str(getattr(attention.scorer, "user_ranking_mode", "product"))
    scored = _score_candidates(
        trace.candidates,
        sims,
        floor=floor,
        now_epoch=trace.now_epoch,
        mode=mode,
        gamma=float(getattr(attention.scorer, "lane1_gamma", LANE1_GAMMA)),
        w_i=float(getattr(attention.scorer, "lane1_w_i", LANE1_W_I)),
        record_vecs=record_vecs,
    )
    slots = attention.select_user_slots_mmr(scored, max_slots=MAX_SLOTS, use_vector_mmr=use_vector_mmr)
    return [s.record_id for s in slots]


def _new_db_path(mode: str) -> Path:
    ts = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
    return Path(f"data/eval_stress_{mode}_{ts}.db")


def _preflight_credentials() -> None:
    """跑真模型前先校验凭证形态：占位符被原样当 key 发出只会换来一次 401，白花一轮。"""
    issues: list[str] = []
    for env_name, label in (("GNW_LLM_API_KEY", "DeepSeek"), ("GNW_EMBED_API_KEY", "硅基流动")):
        value = os.getenv(env_name, "").strip()
        if not value:
            issues.append(f"{env_name} 未设置（{label}）")
        elif any(ord(ch) > 127 for ch in value):
            # 真实事故：<你的硅基流动 key> 里的中文会让 httpx 在拼 HTTP 头时抛
            # UnicodeEncodeError（ascii codec），栈里完全看不出根因是占位符没换
            issues.append(f"{env_name} 含非 ASCII 字符（长度 {len(value)}），HTTP 头只能放 ASCII，必是占位符")
        elif "<" in value or ">" in value or len(value) < 20:
            issues.append(f"{env_name} 疑似占位符而非真实 key（长度 {len(value)}，首字符 {value[:1]!r}）")
    if issues:
        raise SystemExit(
            "[凭证预检失败] " + "；".join(issues)
            + "\n  → 把 PowerShell 里 $env: 的 <...> 占位符换成真实 key 再重试；本脚本只校验形态，不读取、不打印密钥值。"
        )


def run(args: argparse.Namespace) -> dict[str, Any]:
    _preflight_credentials()
    cases = [replace(c, user_query=FIXED_QUERY_PATCH[c.case_id]) if c.case_id in FIXED_QUERY_PATCH else c
             for c in build_30_holdout_cases()]

    missing = [c.case_id for c in cases if c.case_id not in DISTRACTORS]
    bad_len = [k for k, v in DISTRACTORS.items() if len(v) != 12]
    if missing or bad_len:
        raise SystemExit(f"[用例配置错误] 缺干扰项: {missing} | 非 12 条: {bad_len}")

    db_path = Path(args.db) if args.db else _new_db_path(args.mode)
    if db_path.exists():
        raise FileExistsError(f"目标评测库已存在，为防误删请换新路径: {db_path}")

    clock = VirtualClock()
    store = GNWStore(db_path, clock=clock)

    raw_adapter: Any
    if args.mode == "mock":
        from eval_holdout import _make_dryrun_mock_handler

        raw_adapter = _make_dryrun_mock_handler()
    else:
        raw_adapter = OpenAICompatAdapter(
            base_url=args.base_url,
            api_key=args.api_key,
            model_name=args.model,
            temperature=args.temperature,
        )
    proxy = MetricsProxyAdapter(raw_adapter)

    try:
        scorer, effective, banner = resolve_scorer(
            args.scorer,
            clock=clock,
            min_sim_floor=args.embed_floor,
            max_daily_calls=args.embed_max_calls,
            max_daily_rerank_calls=getattr(args, "rerank_max_calls", 300),
            rerank_api_key=os.getenv("GNW_RERANK_API_KEY") or os.getenv("GNW_EMBED_API_KEY"),
        )
    except RuntimeError as exc:
        raise SystemExit(f"[配置错误] {exc}") from exc
    if banner:
        print(banner, flush=True)

    phase_b_on = getattr(args, "phase_b_flags", "on") == "on"
    attention = AttentionEngine(scorer=scorer)
    engine = GNWEngine(
        store,
        proxy,
        attention=attention,
        persona=SYSTEM_PERSONA_V153,
        enable_write_dedupe=phase_b_on,
        enable_recent_drafts=phase_b_on,
        enable_vector_mmr=phase_b_on,
        enable_discrete_importance=phase_b_on,
    )

    traces: list[TurnTrace] = []
    results: list[dict[str, Any]] = []
    bucket_stats: dict[str, dict[str, int]] = {}
    xml_first = xml_retry = xml_fallback_cnt = 0
    total = len(cases)

    for idx, case in enumerate(cases, start=1):
        sid = f"stress_{case.case_id}"
        store.get_or_create_workspace(sid, seed_goal=case.goal_before)
        t0 = clock.now()

        target = store.insert_record(
            Record(
                session_id=sid,
                kind=case.seed_kind,
                content=case.seed_content,
                keywords=case.seed_keywords,
                importance=TARGET_IMPORTANCE,
                due_at=(t0 + 24 * 3600) if case.seed_kind == RecordKind.TASK else None,
                last_accessed_at=t0,
                created_at=t0,
            )
        )
        distractor_ids: list[str] = []
        for i, text in enumerate(DISTRACTORS[case.case_id]):
            rec = store.insert_record(
                Record(
                    session_id=sid,
                    kind=RecordKind.FACT,
                    content=text,
                    keywords=[],
                    importance=DISTRACTOR_IMPORTANCE_PATTERN[i],
                    last_accessed_at=t0,
                    created_at=t0,
                )
            )
            distractor_ids.append(rec.id)

        clock.advance(minutes=case.delay_minutes)
        now_turn = clock.now()

        snap = [
            CandidateSnap(
                record_id=target.id,
                content=target.content,
                importance=target.importance,
                due_at=target.due_at,
                last_accessed_at=target.last_accessed_at,
                created_at=target.created_at,
                is_target=True,
            )
        ]
        for rid in distractor_ids:
            r = store.get_record(rid)
            assert r is not None
            snap.append(
                CandidateSnap(
                    record_id=r.id,
                    content=r.content,
                    importance=r.importance,
                    due_at=r.due_at,
                    last_accessed_at=r.last_accessed_at,
                    created_at=r.created_at,
                    is_target=False,
                )
            )

        proxy.reset_turn()
        res = engine.handle_user_input(sid, case.user_query)

        if res.xml_fallback:
            xml_fallback_cnt += 1
        elif proxy.turn_call_count == 1:
            xml_first += 1
        else:
            xml_retry += 1

        slot_ids = [s.record_id for s in res.slots]
        refreshed = store.get_record(target.id)
        ws_after = store.get_or_create_workspace(sid)

        if case.expect_check == "superseded":
            passed = refreshed is not None and refreshed.status == RecordStatus.SUPERSEDED
        elif case.expect_check == "done":
            passed = refreshed is not None and refreshed.status == RecordStatus.DONE
        elif case.expect_check == "goal_intact":
            passed = ws_after.current_goal == case.goal_before
        elif case.expect_check == "slot_hit":
            passed = target.id in slot_ids
        else:
            raise ValueError(f"未知断言类型: {case.expect_check}")

        slot_hit3 = target.id in slot_ids
        rank1 = bool(slot_ids) and slot_ids[0] == target.id
        noise_slots = [s for s in slot_ids if s != target.id]
        noise_ratio = (len(noise_slots) / len(slot_ids)) if slot_ids else 0.0

        stat = bucket_stats.setdefault(case.bucket, {"total": 0, "passed": 0, "slot_hit": 0, "rank1": 0})
        stat["total"] += 1
        stat["passed"] += int(passed)
        stat["slot_hit"] += int(slot_hit3)
        stat["rank1"] += int(rank1)

        traces.append(
            TurnTrace(
                case_id=case.case_id,
                bucket=case.bucket,
                session_id=sid,
                query=case.user_query,
                now_epoch=now_turn,
                target_id=target.id,
                candidates=snap,
                actual_slot_ids=slot_ids,
            )
        )
        results.append(
            {
                "turn": idx,
                "case_id": case.case_id,
                "bucket": case.bucket,
                "expect": case.expect_check,
                "target_id": target.id,
                "passed": passed,
                "slot_hit_at3": slot_hit3,
                "rank_at1": rank1,
                "noise_ratio": round(noise_ratio, 6),
                "slot_ids": slot_ids,
                "n_candidates": len(snap),
                "llm_calls": proxy.turn_call_count,
                "xml_fallback": res.xml_fallback,
                "seed_content": case.seed_content,
                "user_query": case.user_query,
                "reply": res.reply,
                "goal_before": case.goal_before,
                "goal_after": ws_after.current_goal,
            }
        )
        print(
            f"[{idx:02d}/{total}] {case.case_id:10s} | {case.bucket:28s} | "
            f"rank1={int(rank1)} hit3={int(slot_hit3)} pass={int(passed)} "
            f"slots={len(slot_ids)} noise={noise_ratio:.2f}",
            flush=True,
        )

    # ------------------------------------------------------------------
    # 离线阈值扫描（零网络）
    # ------------------------------------------------------------------
    scan, fidelity = _offline_scan(traces, store, scorer, attention, use_vector_mmr=phase_b_on)

    overall = sum(r["passed"] for r in results) / total
    summary = {
        "mode": args.mode,
        "metric_scope": "stress_holdout_13memories_per_session" if args.mode == "openai" else "mock_dryrun",
        "db_path": str(db_path),
        "model": raw_adapter.model_name,
        "scorer_requested": args.scorer,
        "scorer_effective": effective,
        "user_rank_mode": str(getattr(scorer, "user_ranking_mode", "product")),
        "lane1_gamma": float(getattr(scorer, "lane1_gamma", LANE1_GAMMA)),
        "lane1_w_i": float(getattr(scorer, "lane1_w_i", LANE1_W_I)),
        "rerank_requests": getattr(scorer, "rerank_requests", 0),
        "rerank_cache_hits": getattr(scorer, "rerank_cache_hits", 0),
        "rerank_degraded": getattr(scorer, "rerank_degraded", 0),
        "embed_floor": args.embed_floor,
        "embed_network_texts": getattr(scorer, "network_calls", 0),
        "embed_floor_rejects": getattr(scorer, "embed_floor_rejects", 0),
        "distractors_per_case": 12,
        "target_importance": TARGET_IMPORTANCE,
        "total_turns": total,
        "overall_pass_rate": round(overall, 4),
        "rank_at1_rate": round(sum(r["rank_at1"] for r in results) / total, 4),
        "slot_hit_at3_rate": round(sum(r["slot_hit_at3"] for r in results) / total, 4),
        "mean_noise_ratio": round(statistics.fmean(r["noise_ratio"] for r in results), 4),
        "noise_ratio_aggregate": round(
            (sum(len(r["slot_ids"]) - 1 if r["target_id"] in r["slot_ids"] else len(r["slot_ids"])
                 for r in results) / max(1, sum(len(r["slot_ids"]) for r in results))),
            4,
        ),
        "mean_noise_ratio_filled_turns": round(
            statistics.fmean(
                [r["noise_ratio"] for r in results if r["slot_ids"]] or [0.0]
            ),
            4,
        ),
        "mean_distractors_in_top3": round(
            statistics.fmean(sum(1 for s in r["slot_ids"] if s != r["target_id"]) for r in results),
            4,
        ),
        "xml_first_pass_rate": round(xml_first / total, 4),
        "xml_after_retry_rate": round((xml_first + xml_retry + xml_fallback_cnt) / total, 4),
        "xml_fallback_count": xml_fallback_cnt,
        "buckets": bucket_stats,
        "threshold_scan": scan,
        "scan_fidelity": fidelity,
    }

    _print_summary(summary)
    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    payload = {"summary": summary, "details": results}
    out_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\n完整报告已保存至: {out_path}")
    return summary


def _offline_scan(
    traces: Sequence[TurnTrace],
    store: GNWStore,
    scorer: Any,
    attention: AttentionEngine,
    *,
    use_vector_mmr: bool = True,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """复用内存查询向量 + 落盘记忆向量，重算各档 floor 的检索几何指标（零 HTTP）。"""
    embedder = getattr(scorer, "embedder", None)
    if not hasattr(scorer, "_query_cache") or embedder is None:
        return [], {"skipped": "scorer 非向量实现（lexical 模式无查询向量缓存），跳过离线扫描"}

    before_calls = getattr(scorer, "network_calls", 0)
    # 双阈值已合并：车道一/三粗排的唯一检索门禁 = scorer.min_sim_floor（默认 0.48）。
    # 扫描档低于它时会被它钳住——这正是旧版"四档指标相同"的成因，故重放基准固定取它。
    ref_floor = float(getattr(scorer, "min_sim_floor", USER_SIM_FLOOR))

    # 装一层抛异常桩：扫描期间任何一次网络尝试都必须炸出来
    original_embed = embedder.embed

    def _forbidden(texts: Sequence[str]) -> list[list[float]]:
        raise AssertionError(f"离线扫描期间发生了网络嵌入调用（{len(texts)} 条文本），违反零请求约束")

    query_vecs: dict[str, list[float]] = {}
    record_vecs: dict[str, list[float]] = {}
    skipped_turns: list[str] = []

    embedder.embed = _forbidden  # type: ignore[method-assign]
    try:
        for tr in traces:
            qv = scorer._query_cache.get((tr.session_id, clean_text(tr.query)))
            if not qv:
                skipped_turns.append(f"{tr.case_id}:query_vec_missing")
                continue
            query_vecs[tr.case_id] = qv
            ok = True
            for cand in tr.candidates:
                if cand.record_id in record_vecs:
                    continue
                rec = store.get_record(cand.record_id)
                vec = (rec.meta or {}).get("embedding") if rec else None
                if not isinstance(vec, list) or not vec:
                    ok = False
                    break
                record_vecs[cand.record_id] = [float(x) for x in vec]
            if not ok:
                skipped_turns.append(f"{tr.case_id}:record_vec_missing")

        usable = [tr for tr in traces if tr.case_id in query_vecs and f"{tr.case_id}:record_vec_missing" not in skipped_turns]
        if not usable:
            return [], {"skipped": "无可复算轮次", "skipped_turns": skipped_turns}

        scan: list[dict[str, Any]] = []
        fidelity_match = 0
        fidelity_mismatch: list[dict[str, Any]] = []

        for floor in SCAN_THRESHOLDS:
            rank1 = hit3 = 0
            distractors: list[int] = []
            slot_counts: list[int] = []
            for tr in usable:
                sims = {
                    c.record_id: cosine_similarity(query_vecs[tr.case_id], record_vecs.get(c.record_id, []))
                    for c in tr.candidates
                }
                slot_ids = simulate_slots(
                    tr,
                    sims,
                    attention,
                    floor=floor,
                    record_vecs=record_vecs,
                    use_vector_mmr=use_vector_mmr,
                )
                rank1 += int(bool(slot_ids) and slot_ids[0] == tr.target_id)
                hit3 += int(tr.target_id in slot_ids)
                distractors.append(len([s for s in slot_ids if s != tr.target_id]))
                slot_counts.append(len(slot_ids))

                if abs(floor - ref_floor) < 1e-9:
                    if slot_ids == tr.actual_slot_ids:
                        fidelity_match += 1
                    else:
                        fidelity_mismatch.append(
                            {
                                "case_id": tr.case_id,
                                "simulated": slot_ids,
                                "actual": tr.actual_slot_ids,
                            }
                        )

            n = len(usable)
            scan.append(
                {
                    "floor": floor,
                    "rank_at1_rate": round(rank1 / n, 4),
                    "top3_recall_rate": round(hit3 / n, 4),
                    "mean_distractors_in_top3": round(statistics.fmean(distractors), 4),
                    "mean_slots_filled": round(statistics.fmean(slot_counts), 4),
                }
            )
    finally:
        embedder.embed = original_embed  # type: ignore[method-assign]

    after_calls = getattr(scorer, "network_calls", 0)
    assert after_calls == before_calls, f"离线扫描发生了 {after_calls - before_calls} 次嵌入调用，违反零请求约束"

    fidelity = {
        "scanned_turns": len(usable),
        "skipped_turns": skipped_turns,
        "network_calls_before": before_calls,
        "network_calls_after": after_calls,
        "network_delta": after_calls - before_calls,
        "replay_match_at_floor_045": fidelity_match,
        "replay_mismatch": fidelity_mismatch,
    }
    return scan, fidelity


def _print_summary(summary: dict[str, Any]) -> None:
    tag = "同域干扰项压力实测" if summary["mode"] == "openai" else "mock 演练（非验收）"
    print(f"\n================ 30 轮压力评测汇总 [{tag}] ================")
    print(
        f"模型: {summary['model']} | 打分器: {summary['scorer_effective']} (floor={summary['embed_floor']}) | "
        f"每会话 13 条记忆"
    )
    print(
        f"总通过率: {summary['overall_pass_rate']*100:.1f}% | "
        f"rank@1: {summary['rank_at1_rate']*100:.1f}% | "
        f"slot_hit@3: {summary['slot_hit_at3_rate']*100:.1f}%"
    )
    print(
        f"槽位噪声稀释率: 聚合 {summary['noise_ratio_aggregate']*100:.1f}% "
        f"(有槽轮次均值 {summary['mean_noise_ratio_filled_turns']*100:.1f}%) | "
        f"Top-3 平均干扰项: {summary['mean_distractors_in_top3']:.2f} 条 | "
        f"floor 实际拒绝: {summary['embed_floor_rejects']} 条"
    )
    print(
        f"XML 首次: {summary['xml_first_pass_rate']*100:.1f}% | "
        f"重试后: {summary['xml_after_retry_rate']*100:.1f}% | 降级: {summary['xml_fallback_count']}"
    )
    for k, v in summary["buckets"].items():
        print(
            f"  - {k:30s}: pass {v['passed']}/{v['total']} | "
            f"rank1 {v['rank1']}/{v['total']} | hit3 {v['slot_hit']}/{v['total']}"
        )

    scan = summary.get("threshold_scan") or []
    if scan:
        print("\n---------------- 离线阈值扫描（零网络）----------------")
        print(f"{'floor':>6s} | {'rank@1':>8s} | {'Top-3召回':>9s} | {'Top-3干扰项':>11s} | {'平均槽位':>8s}")
        for row in scan:
            print(
                f"{row['floor']:>6.2f} | {row['rank_at1_rate']*100:>7.1f}% | "
                f"{row['top3_recall_rate']*100:>8.1f}% | {row['mean_distractors_in_top3']:>11.2f} | "
                f"{row['mean_slots_filled']:>8.2f}"
            )
    fid = summary.get("scan_fidelity") or {}
    if fid.get("skipped"):
        print(f"\n[跳过] {fid['skipped']}")
    elif fid:
        print(
            f"\n[复算保真] floor=0.45 时离线复现与实跑槽位一致: "
            f"{fid['replay_match_at_floor_045']}/{fid['scanned_turns']}"
            f" | 扫描期间网络调用增量: {fid['network_delta']}"
        )


def main() -> None:
    parser = argparse.ArgumentParser(description="v1.5.3-stress 同域干扰项压力评测（--scorer rerank 时走 AND 门禁轨）")
    parser.add_argument("--mode", choices=["mock", "openai"], default="openai")
    parser.add_argument("--scorer", choices=["auto", "lexical", "embedding", "rerank"], default="embedding")
    parser.add_argument("--model", default="deepseek-chat")
    parser.add_argument("--base-url", default=None)
    parser.add_argument("--api-key", default=None)
    parser.add_argument("--temperature", type=float, default=0.2)
    parser.add_argument("--db", default=None)
    parser.add_argument("--output", default="data/eval_stress_v152.json")
    parser.add_argument("--embed-floor", type=float, default=USER_SIM_FLOOR, dest="embed_floor")
    parser.add_argument(
        "--embed-max-calls",
        type=int,
        default=1000,
        dest="embed_max_calls",
        help="每日嵌入文本条数上限（注意：内核按文本条数而非请求数记账，13×30+30=420 条）",
    )
    parser.add_argument(
        "--phase-b-flags",
        choices=["on", "off"],
        default="on",
        dest="phase_b_flags",
        help="Phase B 特性开关对照（on=全开默认，off=关闭 Phase B 四项开关）",
    )
    run(parser.parse_args())


if __name__ == "__main__":
    main()
