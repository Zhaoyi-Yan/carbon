# v11 的训练数据与开局经济

v11 从随机权重学习五名榜前选手的指令，实际使用 Athena 风格。在 8 张与训练、验证及测试均无重合的新图上，双方在每张地图各打两个出生位，v11 对冻结的 v10 两个出生位各为 0 胜 8 负。7 场打满，9 场由裁判提前淘汰。全部对局都正常结束。[逐局比分、种子、出生位和文件哈希](../vs-v10/README.md)

## 旧主力的权重从哪里来

前一节的 0–16 比较的是两个完整策略，初始化、网络规模、训练目标、训练数据、搜索与动作处理均有差异。下面四组实验都从随机权重出发，只能比较这个起点下的模仿质量。它们没有测量继承旧网络的增益，也不能将对局差距归因给风格混训。

上游 Master3s2 的作者在策略文件开头注明，网络经过行为克隆和自博弈强化学习。存档可核对权重和作者说明，未包含该作者完整的训练日志。[原版策略说明](https://github.com/Zhaoyi-Yan/carbon/blob/d16f64342a4f09afa5fe7d616ca51ad8b1f3ae2d/opponents/claude-AlphaCarbon-Master3s2.py#L1)

历史 v8 从冻结的 yan-v7 网络载入参数。其 top6-plus 配方在当时榜单前十的 494 张不同地图中，按地图分为 426 张训练、35 张选轮次和 33 张留出测试。训练抽样给前六名合计 83%，第七和第八各 5%，第九和第十各 3.5%。当时第七和第八是自己的旧版本。优化直接对照教师实际的工人及基地动作，加约束限制偏离原模型，并用旧估值和回放目标共同训练价值网络。采用固定通用风格的完整候选对 v7 在四张开发图换位 6 胜 2 负，在另外四张确认图换位同为 6 胜 2 负。[数据和地图划分](https://github.com/Zhaoyi-Yan/carbon/blob/5bda5e5b033b26ac925c02e229e2ba1b6751ab88/analysis/elite-refit/README.md) · [教师名单](https://github.com/Zhaoyi-Yan/carbon/blob/5bda5e5b033b26ac925c02e229e2ba1b6751ab88/analysis/elite-refit/teachers.json) · [抽样与训练损失](https://github.com/Zhaoyi-Yan/carbon/blob/5bda5e5b033b26ac925c02e229e2ba1b6751ab88/experiments/elite_refit/fit.py) · [完整对战](https://github.com/Zhaoyi-Yan/carbon/blob/v11-yan-v8-elite-refit/analysis/elite-refit/ablation/README.md)

从三个冻结文件逐项取出 Base64，解码后计算 SHA-256。v8（标签 v11-yan-v8-elite-refit 的 yan-v8.py）、v9（carbon-baseline-yan-qq-v9 的 yan-v8-own-prior.py）和 v10（carbon-baseline-yan-qq-v10 的 yan-v10-field.py）在下列三项上逐字节相同。v10 另外加入对手动作预测和拦截逻辑。[v10 构建脚本](https://github.com/Zhaoyi-Yan/carbon/blob/df26dca4ce31a4853ed51161d2c6113ef39a943b/experiments/carbon-top5-dec07/build.py)

| 权重包 | 三份文件共有的 SHA-256 |
| --- | --- |
| 主策略网络 `_WEIGHTS` | `f079035d25d944801801fe4574637e990eec4c80ddccf8cf1c23b06b5d4d296b` |
| 价值网络 `_VALUE` | `22afd79f92718ad6811216c574b104c29bab9ee62aa0bf06f9a76aaeed1ef38d` |
| 推演网络 `_V6R_BYTES` | `fea41c4a1ad03c421e4e97e430dc82e8618862e373c7161450c3662b2795361a` |

另一个 Carbon-Zero 实验从 ft3 Apollo 起步，在新对局上使用 PPO 更新权重。首轮 20 万环境步的检查点对冻结起点为 0 胜 8 负。历史 v8、v9、v10 的上述三组权重均可追溯到前十回放微调并采用的 v8。[强化学习试验及逐阶段结果](https://github.com/Zhaoyi-Yan/carbon/blob/c73c2837e7a0ead8c29f0ffe0c17f9416db66e72/analysis/carbon-zero/README.md)

## 相同训练预算下比较教师与地图数

每个设置各从随机种子 617、2411 开始。相同的种子使用相同的初始参数。每次训练抽取 102,400 个回合样本，更新 1,600 步，网络、数据增强和学习率计划相同。每个模型根据相同的 12 张 Athena 验证图上的加权负对数似然选择训练轮次，再在另外 12 张 Athena 测试图上评估。下表是两个随机种子的均值。命中率逐条统计专家下达的指令。完整 v11 使用过更长的训练预算，表中四组均为诊断模型。[逐地图计数、验证历史和随机种子](ablation.json)

| 训练数据 | 训练地图 | 采集员命中率 | 种树员命中率 | 基地命中率 | 加权负对数似然（越低越好） |
| --- | ---: | ---: | ---: | ---: | ---: |
| 五名教师，带风格标签 | 202 | 51.69% | 57.91% | 64.72% | 1.037 |
| 五名教师，带风格标签 | 101 | 50.76% | 57.89% | 65.84% | 1.041 |
| 五名教师，隐藏风格标签 | 202 | 51.35% | 57.91% | 64.89% | 1.046 |
| 只学 Athena | 54 | 53.34% | 59.85% | 67.90% | 0.993 |

五教师等权取样时，Athena 占训练帧的五分之一。专练 Athena 时，全部预算用于这位教师。在两个随机种子上，专练 Athena 的三个角色都比混训更接近 Athena。本次比较把风格差异和目标教师得到的更新次数放在一起，无法单独估计两者分别贡献了多少。101 张地图按预先固定的哈希顺序选取，包含 25 份 Athena 轨迹，202 张含 54 份。这个区间内，加倍地图数量对三种角色的动作准确率影响有限。全量混训从两个种子的随机初始状态到选定轮次，Athena 验证损失分别从 1.466 降至 1.001、从 1.516 降至 1.018。以上结果衡量模仿质量，四个缩短训练的模型未单独打胜率对照。

## 差距出现在前 50 步

第 50 步时所有 16 场对局都还在进行。下表中 v11 和 v10 取自这同一批对局。Athena 取自专家数据的 12 张独立测试图，对手和地图与本地对战不同。最后一列统计第 10 至 50 步（含首尾）现金低于 30 且无树的局面比例。[各局开局状态](opening.json) · [逐阶段资产与基地到货](duel-behavior.json)

| 策略 | 平均现金 | 平均工人数 | 平均树数 | 低现金且无树的局面 |
| --- | ---: | ---: | ---: | ---: |
| v11 | 24.38 | 3.38 | 1.25 | 40.40% |
| v10 | 331.08 | 9.31 | 8.69 | 3.51% |
| Athena | 177.53 | 10.00 | 7.25 | 4.67% |

Athena 训练组的这个比例为 3.52%。v11 自行决策时经常进入专家很少示范如何应对的局面。在 Athena 的 12 张测试图上，用交付版 v11 读取专家当时的观测，34,596 条工人和可招募基地指令中有 20,114 条与专家相同（58.14%）。按整队计算，3,588 回合中有 96 回合的指令全部一致（2.68%）。同一局面可以有多种好走法，整队一致率只描述轨迹分岔的机会。对战中的现金、树木和淘汰记录直接反映了这种打法在 v10 面前的表现。[按地图与队伍规模拆分](coordination.json)

## 复现

先用实验上级目录的 prepare.py 从清单中的官方回放提取数据。用 prepare.py 时指定的同一个缓存目录执行以下命令，duel_behavior.py 及 opening.py 使用仓库附带的官方裁判。四组训练仅读取前五教师的数据。对战档案只供下面的两项开局和行为评估读取。

```sh
d=experiments/top-five-imitation/diagnosis
python "$d/ablate.py" /path/to/cache
python "$d/coordination.py" /path/to/cache
python "$d/duel_behavior.py" "$d/../vs-v10/standard.jsonl.gz"
python "$d/opening.py" /path/to/cache
```
