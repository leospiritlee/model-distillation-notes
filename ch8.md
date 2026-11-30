# 第8章 DistilBERT、MiniLM、TinyBERT 三代压缩

**一句话**：`DistilBERT`、`MiniLM`、`TinyBERT` 分别代表一般领域预训练蒸馏、深度自注意力蒸馏与分层两阶段蒸馏，它们的差别在监督层次，而不只是层数多少。

**为什么需要它**：BERT 类模型效果好却笨重，工业界需要能部署的小版本。三家给出的答案不同：有的把蒸馏放在预训练阶段一步到位，有的只取最后一层自注意力做任务无关压缩，有的把蒸馏铺到每一层并贯穿预训练与微调。若不分辨这些差别，选型就只能看名字与层数，而层数恰恰是最容易误判的指标——一个小模型是不是好用，取决于它从教师那里继承了什么层次的监督。

**核心结构**：`DistilBERT` 在 `general domain pretraining` 阶段做蒸馏，得到一个六层学生，去掉 `token` 类型嵌入与部分结构，是较早被广泛部署的小模型。`MiniLM` 走深度自注意力蒸馏，只蒸最后一层的 `self-attention distribution` 与 `value relation`，用极少结构约束换任务无关可迁移性；`MiniLMv2` 进一步提出 `multi-head self-attention relation distillation`，把注意力头之间的关系也纳入。`TinyBERT` 覆盖嵌入层、每层注意力与隐状态，用 `general domain pretraining` 加 `task-specific finetuning` 两阶段把层次化监督贯穿始终。`Patient KD` 从多个中间层分别蒸馏再集成，`MobileBERT` 则从架构端配合瓶颈结构做任务无关压缩。

**关键设计**：三代的取舍可以压缩成一个问题：要任务无关的通用性，还是要任务特化的精度？`MiniLM` 只取最后一层自注意力，结构约束少、可迁移性强；`TinyBERT` 监督最完整，代价是师生对齐要求最高、流程最重。`DistilBERT` 介于两者之间，把蒸馏放在预训练阶段，产物开箱可用。综合报告口径下的数字——如体积、速度提升比例——必须回一手论文与官方模型卡核对；可直接引用的表述是：TinyBERT 官方仓库以其相对 BERT-base 的缩小倍数与推理加速作为卖点，而这类倍数依赖具体任务与硬件，不是通用结论。

**拆解**：
### 1. DistilBERT：预训练阶段一步到位
`DistilBERT` 把蒸馏放在一般领域预训练里，学生层数减半并精简结构，产物可直接进入下游微调。它的价值在于路径短、部署成熟；局限是监督层次相对有限，遇到对中间表示敏感的任务，未必比更细的蒸馏方案强。

### 2. MiniLM：只蒸最后一层自注意力
`MiniLM` 的取舍很激进：不看特征图，只匹配最后一层的 `self-attention distribution` 与 `value relation`。结构约束少，因此任务无关、可迁移性好。`MiniLMv2` 把头间关系也纳入匹配，用 `multi-head self-attention relation distillation` 在同一思路上多要了一层结构信息。

### 3. TinyBERT：分层加两阶段
`TinyBERT` 把监督铺到嵌入、每层注意力与隐状态，并分成 `general domain pretraining` 与 `task-specific finetuning` 两阶段。监督最完整，效果通常最强，但对齐成本也最高——师生层数与维度要能对应，部署前流程更长。

### 4. MobileBERT 与 Patient KD 的旁支
`MobileBERT` 从架构设计端配合瓶颈结构，体现蒸馏与结构搜索的组合；`Patient KD` 从教师多个中间层分别蒸馏再集成，缓解单层信号不足。它们不是三代主线，却说明压缩不止「蒸哪一层」这一维，结构设计与集成策略同样能改变结果。

**今天怎么做**：先写清你的下游任务是否固定。任务固定且追求精度，优先看 `TinyBERT` 式的分层两阶段；任务多变、要一个通用小模型，优先看 `MiniLM` 一族；要最快拿到可用基线，`DistilBERT` 更省事。选定后再去官方模型卡核对体积与速度数字，不要照抄综合报告里的倍数。以上选型顺序属于「延伸，非语料原文」的判断建议。

<div class="chapend" markdown="1">

**容易误解的地方**：以为层数越少越好。三代差别的核心在监督层次与对齐成本，层数只是结果；脱离任务谈「最小」，很容易选到不合适的模型。

**记住这一句**：三代 BERT 的分水岭是监督层次：`DistilBERT` 省流程，`MiniLM` 求通用，`TinyBERT` 求完整。

</div>
