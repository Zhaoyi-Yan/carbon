# Carbon Genesis 实验

[X7 经济崩溃复盘](x7-study/README.md) 用 889 局既有数据对照同图两场失利，做 44 条短分叉，区分现金、持续收入和基地封锁的作用。附[可离线打开的交互图](x7-study/case.html)。

[Genesis-X7 行动选择](gx7/README.md) 以公开的昆仑听潮为底座，用 Yig-v2 的工人指令训练小型网络。7 张新图换边对 G6 为 2 胜 2 负，对听潮为 3 胜 7 负。未晋级，未上传。

[Genesis-X6 长期经济估值](gx6/README.md) 用前十回放微调 X4-E 两套价值分支。40 局 22 胜 18 负，对昆仑听潮 9 胜 11 负，未晋级。附分段经济账目、提前淘汰核验与交付权重复测。

[Genesis-X5 经济与运输](gx5/README.md) 完成 50 局初筛及 40 局新图复核。运输版对昆仑听潮 7 胜 13 负，完整换边 6 胜 12 负，未晋级。附入库账目及筛选局限。

[Genesis-X4 分项和组合](gx4/README.md) 完成 208 局。E 独立复核对昆仑听潮 15 胜 15 负，对 G6 为 15 胜 5 负，对 G4 为 11 胜 7 负，均按打满的换边配对统计。未晋级。

[Yig-v2 定级赛的 37 连胜](gx4/leader/README.md) 对齐官方事件、树木支出和双方入库，单独比较对大模型榜前十的 14 场，以及对 G4、G6 的两种赢法。

[昆仑听潮复盘](kunlun/README.md) 分析 41 场官方摘要、公开搜索逻辑，以及 G4 和 X2 在同一现金停摆局面上为何错过单招候选。

[Genesis-X 三组 GPU 训练和跨对手测试](gx/README.md) 完成 408 局。X1、X2、X3 对 G4 分别赢 23、22、18 局，各 40 局，均未晋级。提供三份可重建单文件、逐局结果、完整配对与超时统计。

[G14 精简搜索](g14/README.md) 比较六套决策逻辑，共 216 条续局。原批 80 局、补赛 4 局，完整换边样本对 G4 为 18 胜 22 负，对 G6 为 16 胜 24 负，未晋级。附双基地招募后经济停摆的分叉诊断。

[G13 基地封锁与协同突围](g13/README.md) 在 20 张新图换边对 G4 为 21 胜 19 负，对 G6 为 22 胜 18 负，未晋级。附原封锁败局的六个分叉起点和攻防独立测试。

[G12 长途运输、围堵推演和早期现金流](g12/README.md) 在 20 张新图换边对 G4、G6 均为 25 胜 15 负，未晋级。附 88 条配对续局、独立开局测试和连续 240 步无入库的败局复盘。

[G11 全队任务规划与对抗搜索](g11/README.md) 在 20 张新图换边对 G4 为 22 胜 18 负，对 G6 为 20 胜 20 负，未晋级。附 287 个历史局面的候选和估值诊断，以及 38 个重点局面的逐项对照。

[G10 多时段价值网络与自我对战](g10/README.md) 使用 Apple GPU 预训练和三轮强化更新，20 张新图换边对 G6 为 18 胜 22 负，对 G4 为 17 胜 23 负，未晋级。

[G9 失败复盘与前十互打观察](g9/README.md) 在新图对 G6 为 19 胜 21 负，已停止。另分析 58 场前十互打，拆分树净收益与最后 74 步的入库。

[G8 重载风险与拦截分支](g8/README.md) 在 160 个局面上做四组对照，合并版在 20 张新图对 G6 为 18 胜 22 负，未晋级。附 63 次重载阵亡前的可选路线。

[G7 局内对手预测和多步搜索](g7/README.md) 使用 GPU 训练 GRU，继承 G6 主网。历史留出集首选命中率提升约 0.48 个百分点，新图对 G6 为 21 胜 19 负，未晋级。

[G6 微调和前十名打法分析](g6/README.md) 延续 G4 权重与搜索。新图对 G4 为 25 胜 15 负，场均 +190.25，保留为未晋级候选。详见 [分策略对照](g6/STYLES.md)。

[G5.1 开局扩张和 GPU 训练](g51/README.md) 将网络扩大至 106.8 万参数，增加八版本对手池。两版各用 20 张新图对 G4 换边，均为 0 胜 40 负，保留回放和前 50 步的树木归属记录。

[G5 独立强化学习](g5/README.md) 从随机权重完成 8,192 局自我对战，在 20 张新图上对 G4 的 40 局全部负，保留训练和回放证据。G4 仍是本地基线。

[后续 G4 混合策略](g4/README.md) 在两批新图上对 Orbit-V2 合计 32 胜 8 负，包含 V2 续局训练和实战回放。以下保留首轮独立网络的原始结果。

2026-12-19。独立实验分支 `codex/carbon-genesis`。仅本地测评，未提交排行榜。模型由随机初始化训练，Orbit-V2 用作冻结对手和模拟器验证数据源。

## 新图结果

继续使用 Orbit-V2。32 场对战中没有获胜，没有因超时或非法动作判负。按双方均跑满 299 步并且同图两个出生位都完整的标准，30 局计入配对战绩。

|候选|地图批次|完整配对胜负|场均分差|场均阵亡载碳，本方 / V2|
|---|---|---:|---:|---:|
|[G2](evidence/results.json)|首批 4 图|0–8|−7,797.69|2,050 / 124|
|[G2](evidence/replication/results.json)|第二批 4 图|0–8|−8,962.03|1,596 / 91|
|[G3](evidence/escape/results.json)|第二批相同 4 图|0–8|−8,935.34|1,815 / 4|
|[G3R](evidence/recovery/results.json)|第二批重测，3 图计分|0–6|−8,219.47|2,095 / 5|

G3 相对同图 G2 有 3 个出生位分差改善，4 个恶化，1 个不变。场均只改善 26.69 分。G3 的树吸收为 1,122 对 6,568，捕碳员累计在场步数为 1,382 对 2,319。阵亡时载碳反而增加。按 [G3 复盘](evidence/escape/diagnosis.json)，53 次带货损失中，有安全格但候选没覆盖的有 18 次，另有 34 次已经没有安全格。短分叉评分、采样覆盖和持续经营都需要改进。

[恢复实验 G3R](recover.py) 在缺少捕碳员时检查可用资金、人口、剩余时间、己方占位和对方空载威胁，必要时招一名捕碳员。对种子 213309106 的 1 号位，G3 第 122 步失去最后一个工人，第 124 步后长期持有 43.37 却不再招人。G3R 在第 118 步就改变了招募，最后一次招募在第 170 步，第 173 步遭淘汰。该图两局从配对统计排除，提前败局仍记录在 [行动日志](evidence/recovery/actions.jsonl.gz)。其余 7 局终局分数与 G3 相同。[逐步审计](evidence/recovery/audit.json) 里符合恢复触发条件却没有招募的步数从 136 归零。提前结束会缩短观察窗口，这项改动未能改善战绩。不能把少计一张图后的分差当作提升。

下一轮优先重做训练标签和对手应对。先冻结同一批易失去生产能力的起点，补入强对手的低概率拦截、基地封锁和树争夺行动，比较真实策略续局与轻量规则续局的排序一致性。用新地图检验树收入、持续入库和最终胜率，再决定是否扩大搜索。

## 资源预算

[官网首页](https://117.72.210.134/) 当日写每策略 1024 MiB，[静态 Agent 指南](https://117.72.210.134/static/agent-guide.md) 写 512 MiB。两者均要求 CPU 推理、单文件最多 10,000,000 字节、每步基准时间 1 秒。这里按较小值选交付配置，尚未在官网进程验证内存上限。

每次在新进程中从源文件编译，使用同一场验证集比赛 0 号位连续 299 步的可见观测。RSS 包含 Python、PyTorch、权重和临时张量。动作耗时不含裁判通信。机器为 macOS arm64，Python 3.12.16、NumPy 1.26.4、PyTorch 2.5.1，推理单线程。测的是固定回放的资源消耗，不能用于评估胜率。

|策略与计划数 × 应对数|峰值 RSS MiB|均值 ms|P95 ms|最大 ms|
|---|---:|---:|---:|---:|
|Orbit-V2|416.8|122.2|158.4|223.9|
|G2 4 × 2|194.9|15.7|20.4|39.1|
|G2 16 × 8|195.5|13.5|14.5|17.0|
|G2 64 × 32，实战配置|199.3|15.4|20.3|27.8|
|G2 128 × 64|207.0|18.4|21.4|54.4|
|G2 256 × 128|294.0|31.1|41.8|103.4|
|G2 512 × 256，仅压力测试|731.4|95.8|117.0|160.4|
|G3 64 × 32|194.5|14.5|15.3|17.0|
|G3R 64 × 32|197.7|14.4|14.9|20.2|

方案数代表采样次数，可能有重复。联合作用在内存中按笛卡尔积计算，复用棋盘和环面距离表。扩大到 256 × 128 尚有余量，512 × 256 超出静态指南。超过 64 × 32 的配置只测了时间和内存。详见 [测量记录](evidence/memory.json)。

## G0 规则引擎

参照本仓库 Apache-2.0 规则实现 `vendor/zerosum_env/envs/carbon/{helpers,carbon}.py`，重写 15 × 15 默认赛制的 C++17 批量结算。仅供离线训练和验证。每局面 6,288 字节，不保存实体字符串 ID，按观测字典顺序保持工人和树槽位。记录淘汰位与棋盘现金，完整实战的奖励和超时由仓库裁判判断。单文件策略无需编译器或动态库。

* [本地 40 局](evidence/kernel.json) 从种子复现 Orbit-V2 对 Orbit 的 11,960 步，核对两个引擎和日志现金。
* [公开 170 局](evidence/public_check.json) 从首帧开始复现另 50,830 步。两批均不在中途重置，对现金、工人顺序/位置/职业/载碳、树位置/归属/年龄、基地和 225 格碳量逐步精确比较。对齐范围不包含树的统计元数据、实体 ID 和可见性过滤。
* 重复同一中盘单步，256 份状态和指令约 1.54 MiB，每秒约 176 万步。65,536 份约 394.5 MiB，每秒约 133 万步。仅测结算，排除克隆、网络推理和生成行动。

## G1 模仿与估值

数据源为 [公开快照 14bc695](https://github.com/JUZI1/carbon-league-replays/tree/14bc695f8f08d369a859085eb37789bd9c0c5015)，沿用 [分组清单](../experiments/orbit-v2/manifest.json)，只取有前 20 名标记的座位。每份回放先核对 SHA-256。按初始布局隔离为 118 局训练、25 局验证、27 局测试，分别有 47,840、9,867 和 11,063 个决策。观测取当前步，标签取下一帧的行动。自行追踪视野、历史采集信息和初始镜像对称性，双方预测均从当前行动方的信息出发。

[网络](policy.py) 采用 38 个输入平面、48 通道、4 个环面残差块、工人及招募动作头、未来 10/30 步与终局现金分差变化头，共 169,803 参数。训练用本地 MPS、D4 增广、AdamW 和 12 轮单周期学习率，以验证集动作交叉熵选中第 12 轮。[测试记录](evidence/train.json) 显示工人动作一致率 76.33%，基地 92.64%（包含不招募）。三个估值头的平均绝对误差为 136.6、259.8、822.7，预测分差不变时为 200.1、344.4、1005.5。实战采用八方向平均输出。

## G2 配对分叉

每个高手座位取 12 个带固定随机偏移的起点。训练集 1,920 个局面，每个取 16 套行动 × 8 个应对。验证集 396 个和测试集 444 个局面各取 64 × 32。合计 1,966,080 条分叉。候选和特征生成后才读取离线全图。每套己方行动面对相同的对方首步和相同的续局随机种子，之后双方依局面用轻量规则重新决策。记录第 10、20 步，若到第 299 步则停止。续局没有运行 V2 或复用高手后续动作。

[排序器](fit_ranker.py) 在相同起点及应对内学习差异。目标为 20 步后现金分差，加上剩余时间折扣后的可运回载碳、工人数和树存量之差，系数为 0.55、25、32。终局资产权重归零。由验证集选定 64 × 32、先验系数 8。线上格式只需对 45 维交互特征批量打分，无需现场运行 C++ 续局。

[独立短分叉](evidence/ranker.json) 相对第一个贪心方案，平均 10/20 步现金分差改善 6.76/8.57 分。按地图等权的综合目标改善 5.03，按地图重采样 95% 区间为 −1.19 至 +11.82。剩余不超过 20 步的 53 个局面平均 −3.94。规则续局的微弱收益没有转化成第一批整局胜利。

## G3 撤退路线

G2 第一批四图换边 0 胜 8 负，平均 −7,797.69。第 50 步平均落后 150，第 100 步落后 1,279。载碳工人阵亡前携带量场均 2,050，对手 124。树吸收场均 1,929，对手 6,298。[逐次诊断](evidence/diagnosis.json) 复算了 74 次带货损失时的行动。其中 34 次没有一步能避开全部可达威胁，占损失量的 72%。另有 31 次可选的联合方案中有安全格，9 次有几何安全格但候选没有覆盖。安全格只看敌方足够轻的捕碳员及可能招募的位置，不保证下一步获利。阵亡时的载碳也不等于净扣分。

[路线搜索](escape.py) 为每名载碳至少 5 的捕碳员建立 32 个对手应对下的距离表。首步固定对方应对，再向后三步计算对方可以到达的格子，逆推五个动作的最低风险。对未采样到的当步威胁保留权重，并检查剩余步数能否回库。同时影响候选生成和排序，网络和计划数量保持不变。这里把未来威胁按可达范围近似，没有精确模拟连续三步的碰撞、交易和树吸收。

## 重建和复核

仓库根目录执行。使用 Python 3.12、PyTorch 2.5.1、NumPy 1.26.4、jsonschema，模拟器用支持 C++17 的 clang++。固定的基线标签为 `carbon-baseline-yan-qq-orbit-v2`，提交 `27901046df3c987846ecb6cc15c3af14a2b59dce`，生成文件 SHA-256 为 `9a73969d7a9abe8f7484a7c923c5decd510f5d5b3acffe30a1ac784ed64c96b5`。基线接受本地显式文件路径，生成说明见 [Orbit-V2](../experiments/orbit-v2/README.md)。三个候选的具体 SHA 和地图见各自 schedule.json。

重建无需回放快照。以下命令生成三份单文件，随后从种子、行动与仓库裁判复验所有完整对局。保留旧成绩和逐局分差，包括所有负场。复验不再调用任何策略。

```sh
python3 genesis/export_all.py arena-runs/genesis-export
python3 genesis/verify.py
```

完整训练需要上述公开快照的目录 `SNAPSHOT` 和基线文件 `V2`。以下训练和对战在新的空目录运行，避免混用历史结果。重训时 MPS 算法和浮点库可能引入偏差，已保存的权重和构建脚本用于逐字节核验。

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
export GENESIS_DIR="$PWD/arena-runs/genesis-retrain"
mkdir -p "$GENESIS_DIR"
clang++ -std=c++17 -O3 -ffp-contract=off -Wall -Wextra -shared -fPIC genesis/kernel.cpp -o "$GENESIS_DIR/kernel.so"
python3 genesis/check.py "$GENESIS_DIR"
python3 genesis/public_check.py "$SNAPSHOT" "$GENESIS_DIR"
python3 genesis/profile_memory.py "$GENESIS_DIR/fixture.jsonl" --prepare "$SNAPSHOT"
python3 genesis/data.py "$SNAPSHOT" "$GENESIS_DIR"
python3 genesis/train.py "$GENESIS_DIR" --epochs 12
python3 genesis/forks.py "$SNAPSHOT" "$GENESIS_DIR" 4
python3 genesis/fit_ranker.py "$GENESIS_DIR"
python3 genesis/build.py "$GENESIS_DIR"
python3 genesis/test_genesis.py
python3 genesis/batch.py "$GENESIS_DIR" "$V2"
python3 genesis/memory_sweep.py "$GENESIS_DIR" "$V2"
python3 genesis/diagnose.py "$GENESIS_DIR"
python3 genesis/holdout.py "$GENESIS_DIR" "$V2" replication
python3 genesis/holdout.py "$GENESIS_DIR" "$V2" escape
python3 genesis/rescue.py "$GENESIS_DIR" "$V2"
for variant in replication escape recovery
do
    python3 genesis/diagnose.py "$GENESIS_DIR/$variant" "$GENESIS_DIR"
done
python3 genesis/recovery_check.py "$GENESIS_DIR"
python3 genesis/profile_memory.py "$GENESIS_DIR/fixture.jsonl" --strategy "$GENESIS_DIR/escape/Genesis-G3.py"
python3 genesis/profile_memory.py "$GENESIS_DIR/fixture.jsonl" --strategy "$GENESIS_DIR/recovery/Genesis-G3R.py"
```
