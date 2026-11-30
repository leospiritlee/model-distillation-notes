## 序：从一个软标签，到一条压缩链

训练一个笨重的模型往往比部署它容易得多。集成一组模型、或训练一个带强正则的大模型，能从高度冗余的数据里榨出结构；可到了面向大量用户的那一刻，延迟、算力与显存都变得苛刻。知识蒸馏给出的回答是：把笨重模型学到的东西，迁移进一个更适合部署的小模型。它迁移的不是参数数值，而是输出分布里那部分超出硬标签的相对关系——人们叫它暗知识。

这本专题精读沿着一次迁移走十二章。先看为什么要小模型、暗知识藏在软标签的哪里、温度怎么把 logit 摊开；再看特征与关系怎么把监督从输出层推进到中间层与样本之间；然后转向自蒸馏、数据蒸馏与序列蒸馏这三条不同的路线；接着落到 DistilBERT、MiniLM、TinyBERT 三代 BERT 压缩，和大模型侧的 MiniLLM、在线策略、GKD 与 Orca 一族；最后把蒸馏与剪枝、低秩、量化叠成一条压缩链，并回答什么时候这笔账根本不划算。

**分工**：与《主流AI技术精读》不同，那本给方法地图；与《机器学习系统精读》不同，那本讲训练与推理系统怎么跑起来；与《端侧AI推理精读》不同，那本讲部署侧的量化和内核。这本只问一件事：分布怎么从教师迁到学生，压缩手段怎么组合，代价落在哪里。

## 蒸馏链路全景图

```text
+------------------------------------------------------------------+
| FROM A SOFT LABEL TO A COMPRESSION STACK                          |
|                                                                  |
| [1] why small -> [2] dark knowledge -> [3] temperature / logit    |
|       -> [4] feature & alignment -> [5] relation & teacher-student|
|       -> [6] self-distill -> [7] data & sequence                  |
|       -> [8] three BERTs -> [9] MiniLLM & sequenced KD            |
|       -> [10] on/off-policy, GKD & Orca                           |
|       -> [11] prune / low-rank / quantize -> [12] when not to     |
+------------------------------------------------------------------+
```

这不是模块调用顺序，而是「一份知识要被搬走时，依次要经过哪些关口」：先问为什么要搬、搬的是什么，再问从哪一层搬、用什么目标搬，最后问压缩链上还有谁一起出力、什么时候不该搬。越往后，代价越从训练损失变成部署账与查询账。

## 十二章一句话速查表

| 章 | 主题 | 一句话 |
|---|---|---|
| 1 | 为什么小模型值得做 | `knowledge distillation` 迁移分布，不是把模型剪小 |
| 2 | 暗知识与软标签 | `dark knowledge` 是 `soft target` 里多出来的类间关系 |
| 3 | 温度与 logit 蒸馏 | `temperature scaling` 摊开 `logit`，让分布可比 |
| 4 | 特征蒸馏与对齐 | `feature distillation` 用 `projection layer` 对齐中间层 |
| 5 | 关系蒸馏与师生 | `relation distillation` 对齐 `relation matrix`，不看绝对值 |
| 6 | 自蒸馏与 born-again | `self-distillation` 自己教自己，收益像隐式正则 |
| 7 | 数据蒸馏与序列蒸馏 | `data distillation` 压数据，`sequence distillation` 压生成分布 |
| 8 | 三代 BERT 压缩 | `DistilBERT`、`MiniLM`、`TinyBERT` 差在监督层次 |
| 9 | MiniLLM 与 sequenced KD | `MiniLLM` 用 `reverse KL` 配 `policy gradient` |
| 10 | 在线与离线策略 | `off-policy` 用静态目标，`on-policy` 覆盖学生自己的错 |
| 11 | 与剪枝低秩量化叠加 | `pruning`、`low-rank factorization`、`quantization` 组合出压缩链 |
| 12 | 边界与不划算 | `distillation scaling law` 分配算力，`capacity gap` 定天花板 |

## 症状 → 章节

| 你遇到的症状 | 先翻哪一章 |
|---|---|
| 部署延迟与显存撑不住，想先搞清楚蒸馏能不能帮 | 第 1 章、第 11 章 |
| 只用硬标签训练，学生学不会类间相似性 | 第 2 章、第 3 章 |
| 温度与损失权重怎么调都没有可比结果 | 第 3 章 |
| 师生层数或维度不一致，无法直接对齐 | 第 4 章、第 5 章 |
| 教师明显比学生大很多，绝对值怎么都对不上 | 第 5 章、第 12 章 |
| 没有更强的外部教师可用 | 第 6 章 |
| 数据太多想浓缩，或生成任务总有暴露偏差 | 第 7 章 |
| 要在几个 BERT 小模型之间选一个 | 第 8 章 |
| 开放生成里学生的分布和教师对不齐 | 第 9 章、第 10 章 |
| 教师查询太贵，或想用理由监督省数据 | 第 10 章 |
| 蒸馏完还想再压一层 | 第 11 章 |
| 不确定这笔投入到底值不值 | 第 12 章 |

## 20 个自测问题

1. `knowledge distillation` 与 `model compression` 是什么关系，为什么说前者不是后者的同义词？
2. `dark knowledge` 具体藏在输出分布的什么地方？
3. 为什么 `soft target` 比 `hard label` 提供更多信息？
4. `temperature` 升高时分布怎么变，趋近一是退化成什么？
5. `logit distillation` 需要访问中间表示吗？
6. `Kullback Leibler divergence` 和 `mean squared error` 两条拟合路径差在哪？
7. 温度 T 下的梯度放大效应对 `distillation weight` 提出了什么要求？
8. `feature distillation` 为什么要 `projection layer`？
9. `hint layer` 与输出层监督各给什么信号？
10. `attention map` 与 `feature map` 可以分别对齐什么？
11. `relation matrix` 描述的是样本关系还是通道关系？
12. `Gram matrix` 在哪一类关系蒸馏里出现？
13. `teacher student architecture` 同构与异构各自付出什么代价？
14. `self-distillation` 为什么常被解释成隐式 `label smoothing`？
15. `Born Again Neural Networks` 的一代怎样监督下一代？
16. `dataset distillation` 与 `dataset condensation` 被蒸馏的对象是什么？
17. `sequence-level knowledge distillation` 怎样缓解 `exposure bias`？
18. `DistilBERT`、`MiniLM`、`TinyBERT` 在蒸馏层次上分别做到哪一步？
19. `MiniLLM` 为什么用 `reverse KL` 而不是普通交叉熵？
20. `distillation scaling law` 把算力在哪三件事之间分配？

## 一个提醒

**编排说明**：十二章的顺序、场景切入、速查表、自测问题与「症状 → 章节」映射，都是编排者为了便于阅读而搭的骨架，属于「延伸，非语料原文」；这些句子整行不加行内代码标记。行内代码只用于语料中确实出现的标识符，凡语料未展开的现代做法只在「今天怎么做」里出现并同样标注。

**口径说明**：一手论文与官方文档逐字留存，是机制与术语精确写法的依据；综合调查报告只补工程判断。凡比例、倍数、速度、成本、温度取值、损失权重与趋势的数字，一律标注「综合报告口径」，请回一手论文与官方文档核对，并以你实际使用的框架版本为准。报告自述以官方模型卡为准的口径照录，不替来源调和。

**明确不写**：不写完整的梯度推导与损失函数求导细节，不写某个框架的逐版本调参手册，不写数据集榜单排名与价格，不写法律与合规结论。需要动手时建议先按官方文档搭最小可运行链路，再回到章节里的判断清单逐项核对；所有外部链接的有效性与合规性请自行核验，本册不构成法律意见。