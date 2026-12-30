# GNW-Lite v2.0

受**全局神经工作空间理论（Global Neuronal Workspace, GNW）**启发的本地确定性三车道认知与长期记忆引擎，附带零联网离线检索适配器与 PySide6 桌面端。

## 核心特性

- **确定性三车道认知内核（`gnw_lite/`）**
  - **车道一（`user_input`）**：严格 Top-3 意识槽位瓶颈、`opt_d` / `opt_d_hybrid` 混合检索、向量 MMR 去重、写入期两级防滚雪球（含否定/改口豁免）与槽位外活跃待办速查索引。
  - **车道二（`alarm`）**：截止前 2 小时硬契约批量闹钟，指数退避冷却（4h → 8h → 16h）与超期平滑收口。
  - **车道三（`background`）**：`bge-m3` 粗排 + `bge-reranker-v2-m3` 精排独立 AND 门禁、24h 主题级冷却、预算耗尽 0 网络早退。
  - **Prefix Cache 友好提示词布局**：静态协议规范置顶，动态时间/槽位/对话置后。
- **零联网 Decathlon S2 离线检索适配器（`gnw_lite/s2_adapter.py`）**
  - 默认主配置 `mode="4d2b"`（**4 Dense + 2 Bigram 专槽融合**），零外部 API 调用、纯本地 NumPy + 字符 Bigram 覆盖率。

## 基准实测（可复现）

- **Decathlon S2「雾港接力」（10,000 题，统一 `BAAI/bge-m3` 1024d 向量，Top-6 找齐率）**：
  - `GNWLiteS2Retriever(mode="4d2b")`：**75.70%**（中文 77.19% / 英文 69.75%，相对同向量纯 Dense `71.49%` 净增益 **+4.21%**）
  - 原生 Top-3 混合模式（`Dense + 0.20 * Bigram`）：**63.17%**（相比原版 MMR 0.80 Top-3 `52.67%` 提升 **+10.50%**）
- **Decathlon S1「回声湾」（150 轮在线对话 / 90 题，`deepseek-chat` + `bge-m3`，严格 Top-3）**：
  - 严格通过 **73/90（81.1%）**，答案命中 **83/90（92.2%）**，写入留存 **57/57（100.0%）**，XML 首次解析 **100.0%**。

## 快速使用（S2 离线检索适配器）

```python
from gnw_lite.s2_adapter import GNWLiteS2Retriever

retriever = GNWLiteS2Retriever(mode="4d2b")  # 默认主配置：4 Dense + 2 Bigram
res = retriever.evaluate_room(documents=docs, queries=queries, top_k=6)
# res["results"] -> [{"queryId": ..., "hits": [{"id": ..., "score": ...}], "latencyMs": ...}]
```

## 运行测试

```powershell
python -m pytest tests -q
```

## License

[MIT](./LICENSE)
