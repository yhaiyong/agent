# 设计阶段：BM25 与 RRF 混合检索

> **状态：OpenSearch 双路检索实现已接入，真实 OpenSearch 2.19.0 冒烟联调通过；正式部署联调与检索质量评测待完成。** OpenSearch 同时执行 BM25 与 kNN 向量召回，再做 RRF。

## 背景与目标

原实现将文档切片写入 ChromaDB 并由其执行语义召回。当前改造将知识文本和 384 维向量统一写入 OpenSearch；其他记忆场景仍使用 ChromaDB。

实现使用 OpenSearch 同时提供 BM25 关键词召回和 kNN 向量召回，并将两路排名用 Reciprocal Rank Fusion（RRF）融合。向量由 `all-MiniLM-L6-v2` 函数生成，OpenSearch 保存向量与文本；启动迁移开关将旧 Chroma 知识复制过去。ChromaDB 服务仍供情景记忆和画像使用。真实容器联调使用确定性 384 维测试 embedding 验证 OpenSearch kNN API 与融合链路，不代表生产 embedding 的向量质量评估。

## 当前实现与本设计边界

| 环节 | Python 版当前状态 | 本设计拟议状态 |
| --- | --- | --- |
| 文档切片、身份、版本 | 已实现 | 知识片段正文与向量写入 OpenSearch |
| 单路召回 | 原 Python 版本通过 ChromaDB 向量召回 | 已切换为 OpenSearch BM25 与 kNN 向量候选召回 |
| 多查询 | 查询改写后并行调用知识搜索 | 每个子查询均走两路召回，再按片段身份去重融合 |
| 排序融合 | 当前按去重后的候选交 LLM rerank | 单次查询的 BM25/向量候选已做 RRF，多查询仍由既有外层去重并交 rerank；跨改写子查询的 RRF 尚未实现 |
| 评测 | 现有评测不构成混合检索对照实验 | 仍需新增检索标注集与基线对比 |

Java 版是另一套实现：其 `KnowledgeBaseService` 已有本地 BM25 与语义/Hash Vector 分数的加权融合。它可以提供实现经验，但不是 Python 版已落地的能力；当前源码也不能据此声称 Java 或 Python 已使用 RRF。两版的分词、存储、排序公式和结果不可直接等同。

## 拟议检索流程

```text
文档导入/更新
  └─ 现有切片与稳定 chunk ID → OpenSearch 文本 + knn_vector

用户 query → 原 query + 查询改写
  └─ 每个子 query 并行执行
       ├─ OpenSearch kNN Top-N ─┐
       └─ OpenSearch BM25 Top-N ┴→ RRF 融合与片段去重
                                     ↓
                              多子查询聚合
                                     ↓
                          现有 LLM rerank / Top-K
                                     ↓
                           返回兼容的片段结果
```

1. **索引输入（已实现）**：使用现有切片正文、metadata 和稳定 chunk ID，作为 OpenSearch 的文档 ID。
2. **文本分析器与向量（已实现）**：OpenSearch 标准 analyzer 用于 BM25，额外 CJK n-gram 子字段覆盖中文；384 维向量由 ChromaDB 默认 `all-MiniLM-L6-v2` 函数产生并存入 `knn_vector`。
3. **并行召回（已实现）**：单次 query 请求 OpenSearch kNN 与 BM25 候选，候选深度为 `min(max(top_k*4,20),100)`。kNN 故障时使用 BM25 命中降级。
4. **单查询 RRF（已实现）**：按两路排名融合。排名从 1 开始，未命中的文档不计该路贡献：

   `rrf(d) = w_bm25 / (k + rank_bm25(d)) + w_vector / (k + rank_vector(d))`

   当前 `k=60`、两路等权。相同片段在两路中都出现时累加贡献；稳定 chunk ID 用于去重。参数尚未经过离线调优。
5. **多查询聚合**：原问题与改写问题各自得到一份融合排名。先在每个查询内部完成两路 RRF，再按唯一片段 ID 在查询间做 RRF 累加，以消除改写查询数量或候选分数尺度对排序的直接影响。原问题与改写问题是否等权、是否单独提高原问题权重，通过消融评测决定。
6. **后处理（已实现）**：按融合分数降序稳定排序，平分时用 chunk ID 保持确定性；再将候选交给现有 LLM rerank，返回既有字段并增加 `retrieval_method`。融合分数不是概率，也不再表示原来的 Chroma 相似度。

## 索引一致性与故障处理

OpenSearch 是 Python 知识库检索的唯一索引与存储；OpenSearch-only 模式不连接 ChromaDB。默认迁移开关打开时仅启动阶段读取旧 Chroma 知识集合。

文档新增与覆盖写入 OpenSearch；默认迁移会读取旧 ChromaDB `knowledge_base` 集合，使用旧 metadata 中的稳定 ID 逐片迁移。迁移完成后设置 `OPENSEARCH_MIGRATE_FROM_CHROMA=false`，部署可去掉知识库对 ChromaDB 的访问路径。

OpenSearch 连接失败时，生产环境初始化失败；开发环境可暂时退回旧 Chroma 语义检索。迁移运行前应保留 Chroma 数据备份，并核对 OpenSearch 文档数、抽样内容和向量维度。

OpenSearch 索引名由 `OPENSEARCH_INDEX` 配置（当前默认 mapping 版本 v4），连接地址由 `OPENSEARCH_URL` 配置；schema 变化需切换版本化索引并重建数据。

## 离线评测计划

先建立人工标注查询集，覆盖普通语义问法、错误码/型号/订单号等精确词项、同义改写、长尾术语、无答案问题和易混淆问题。标注相关片段 ID 或相关等级，查询集按场景分层；固定语料快照、切片版本和索引版本，避免把数据变化误判成排序变化。

在相同语料和查询集上比较：

| 对照组 | 目的 |
| --- | --- |
| 当前 ChromaDB 向量召回 | 线上现状基线 |
| BM25 单路 | 判断词法检索本身的覆盖 |
| BM25 + 向量 RRF | 衡量混合召回增益 |
| 混合召回 + 现有 LLM rerank | 衡量完整候选链路效果和成本 |

主要检索指标为 Recall@K、MRR@K、nDCG@K；同时报告精确术语子集和语义问法子集结果、无答案误召回、端到端延迟与模型重排调用量。做 BM25/向量权重、候选深度、RRF 常数、多查询聚合方式和 tokenizer 的消融。需要按查询分组报告变化，不能仅凭总平均值宣称提升。

只有在离线指标达到事先约定的验收门槛，且延迟、内存和索引构建成本可接受后，才进入影子流量或小比例灰度；灰度期间与当前结果并行记录，不改变回答上下文。确认回归和回滚方案后再考虑默认启用。具体阈值需依据业务风险和标注集规模确定，当前没有评测数据，因此本设计不填写效果数字。

## 分阶段实施建议

1. 固化当前向量检索的离线基线和标注集，保存固定语料快照。
2. 实现可独立重建的 BM25 索引与中文 tokenizer，先验证增删改、重启恢复和 revision 一致性。
3. 实现单查询双路召回与 RRF，增加来源排名观测；保持现有返回结构和向量-only 回退开关。
4. 接入查询改写多路结果聚合和现有 rerank，运行消融评测并评估延迟、内存与成本。
5. 根据评测结果决定是否灰度、如何设定验收门槛；没有足够收益时保留为可选策略，不替换已验证基线。

完成 OpenSearch 双路检索切换与评测前，不应声称已实现或检索效果提升。
