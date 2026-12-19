# Genesis G5.1 开局扩张实验

本轮保留 G4 作为本地基线。G5.1 在新图换边对局中 0 胜 40 负，未晋级。独立随机初始化的 GPU 候选增加护树分工，另 40 局也全部负。未上传排行榜。

## 方法与可核验的训练记录

- [网络](network.py) 有 1,068,161 个参数，上一版有 6,545 个。每步把工人和基地的候选行动编码成 64 维向量，按在场单位做均值与最大值汇总，再拼入 28 个全队特征。四个 512 宽的隐藏层输出全队上下文，为各个工人的具体行动调分。价值网络单独拟合双方经济差的折扣回报。
- [自对战](learn.py) 从种子 6318701 的 [随机初始化](evidence/random.npz) 开始。每 6 批训练 5 批 50 步开局和 1 批完整赛程。120 批共 11,520 局，其中 9,600 局开局、1,920 局完整赛程，累计 1,054,051 个环境步。两个座位均参与 PPO 更新。见 [训练记录](evidence/self.json) 和 [自对战权重](evidence/self.npz)。
- [奖励](reward.py) 按双方现金变化、可回库载碳、人员价值和树未来至多 24 步的估计净资产变化计分。开局截断时保留存量价值，真终局按现金和胜负结算。完整地图只供离线裁判结算和计算训练奖励。决策输入仅包含可见碳、历史估计和双方公开信息。
- [对手池](league.py) 每轮冻结当前策略，在独立进程与 G4 换边 4 局，再与 G5、G2、G3、G3R、Orbit、Orbit-V2、v9 各换边 2 局。共 4 轮、72 局、3,600 个开局决策，仍使用 300 步规则。每轮用己方实际采样的行动和回报继续更新。对手的指令只交给裁判，训练器不继承对手参数，不拟合对手行动或估值。见 [对手 SHA、席位和更新记录](evidence/league.json) 以及同目录的四份 league 行动记录和 [最终参数](evidence/policy.npz)。
- [联合采样](core.py) 根据停留种树和夺树动作预留资金。单文件部署用 NumPy 重现策略和价值网络，叠加 [开局行动偏置](expansion.py) 和 [多步搜索](search.py)。复用 G5 的模拟器和规则框架。手写行动偏置、搜索及网络共同决定表现，没有单独隔离扩容的因果效果。

## G5.1 对 G4

[冻结协议](evidence/schedule.json) 指定标签 `carbon-baseline-genesis-g4`，提交 `c7f76304c55af528f0f4fc9d846d19ad00cca354`，G4 文件 SHA-256 为 `3c30a01c041f4ebd1bcb856199f1c0c9b112926128424d236ba2686ac56ddd8d`。20 张留出图各打两个座位。只有双方正常结束且两局都打满 299 步的地图计入完整配对。晋级标准要求全部 40 局完整，至少 27 胜，每个座位超过 10 胜，至少 15 张图两局总分差为正，场均分差为正，候选零慢步。

[逐局结果](evidence/results.json) 和 [行动及每步现金](evidence/actions.jsonl.gz) 保留全部败局。7 局提前淘汰，双方程序均无异常。13 张完整配对图上两个座位各 0 胜 13 负，场均分差分别为 −7,763.35 和 −7,790.48，合计均值 −7,776.92。实际对战 G5.1 每步平均 270.57 毫秒，最慢 573.57 毫秒，双方零慢步。评测部分时段同机进行下一版 GPU 训练。

[经济复盘](evidence/economy.json) 中前 50 步覆盖全部 40 局。差额取 G5.1 减 G4。

|时点|现金差|入库差|树净收益差|招募支出对差额的贡献|持树数 G5.1 / G4|
|---|---:|---:|---:|---:|---:|
|25|−8.27|−24.97|−24.55|+41.25|2.60 / 2.20|
|50|−254.36|−104.89|−207.97|+58.50|2.65 / 8.58|

第 50 步前，G5.1 累计新种 5.95 棵，G4 新种 5.28 棵。双方夺树次数为 1.65 和 4.95。[首夺追踪](evidence/retention.json) 对每棵树只记第一次被抢。在能完整观察后续 10 步的树中，G5.1 的 208 棵有 104 棵被抢，G4 的 153 棵有 10 棵被抢。G5.1 种植前己方最近采碳员相距至多 3 格时为 29/89，超过 3 格时为 75/119。位置和地形同时影响选址、护卫与敌方行为，这些比例只能说明相关性。

上一轮 G5 与本轮使用不同的新图，开局现金差均在 −255 左右。新种树数量提高，但没有形成经济领先。[关闭搜索的随机初始化对照](evidence/ablation.json) 中，训练后策略在另 96 张图换边 192 胜，场均 +3,889.76。该对照只能说明学习效果超过自身随机起点。

单文件 5,348,419 字节，SHA-256 为 `9000123ae246c86031888640027a330a081a891f4728515dc13973c08798d795`。[独立进程测试](evidence/memory.json) 299 步峰值 212.63 MiB，最慢 205.35 毫秒。

## G5.1 GPU 训练与护树分工

第二版用 [独立的随机权重](mps/random.npz) 开始，种子 6351867。沿用相同的网络和开局课程，Apple MPS 加速网络前向及参数更新。每批 128 张地图，96 批合计 12,288 局，10,240 局开局、2,048 局完整赛程，累计 1,124,352 个环境步。再换 36 张训练图，进行同样的 72 局对手池开局训练。保留 [自对战日志](mps/self.json)、[训练对抗](mps/league.json) 与 [最终权重](mps/policy.npz)。

[护树方案](protection.py) 在根节点按树的剩余寿命、邻格碳和敌方种树员距离评估威胁，给低载碳采集员分配拦截位置，最多分派三人。种树员同时比较可防守的树位和可夺的敌树，尽量分散目标。若己方已有种树员且采集员不足，优先补充采集员。

[独立留出组](mps/schedule.json) 使用另外 20 张地图。[完整行动](mps/actions.jsonl.gz) 和 [逐局结果](mps/results.json) 包含每张地图双方换边记录。40 局全负，2 局提前淘汰，零程序错误，双方无慢步。18 张完整配对图上 0 号位 0 胜 18 负，场均 −6,835.73。1 号位 0 胜 18 负，场均 −6,786.76。完整配对合计场均 −6,811.25，按分项均值约为入库 −4,770.5、树净收益 −1,953.3、招募资金差 −87.5。正式对战每步平均 254.17 毫秒，最慢 451.84 毫秒。

|前 50 步，40 局均值|GPU 版|G4|
|---|---:|---:|
|累计新种|3.775|7.325|
|累计夺树|1.275|1.625|
|当前持树|3.425|7.675|
|累计树吸收|214.67|579.03|
|在场工人|8.875|9.700|

[经济复盘](mps/economy.json) 中第 50 步现金差 −216.77，其中入库差 −28.00、树净收益差 −209.02、招聘支出差 +20.25。第 100 步现金差已扩大到 −1,776.77，入库差达到 −1,041.27。GPU 版只在 7 局第 50 步有现金优势，最终都没守住。[10 步内被夺的比例](mps/retention.json) 为 31/130，对手为 10/226。两批同时改变训练种子、样本、批量、策略规则和评测地图，无法断言护树规则单独带来多少收益。[同规则、关闭搜索的对照](mps/ablation.json) 中完整配对为 190 胜 0 负，原始 192 局均保留。

单文件 5,352,875 字节，SHA-256 为 `fae83003da25eeae6986b00d1ea3ea3f1a9c0a2f9aef7633c6b69b130431b08a`。[独立进程测试](mps/memory.json) 299 步峰值 227.88 MiB，最慢 294.42 毫秒。两版部署均只需标准库和 NumPy。两版均完成 9 项单元测试和对手池更新重放校验。

## 回放诊断和下一步

[离线诊断脚本](agreement.py) 使用历史 G4 对 V2 的 40 局前 50 步。按 G4 当时的视野恢复记忆，对比 G4 实际行动与 G5.1 的贪心提案，不展开多步搜索。该任务没有向策略训练提供动作标签。见 [首版](evidence/agreement.json) 和 [GPU 版](mps/agreement.json)。

|指标|样本|首版训练后|GPU 版训练后|GPU 版加战术调整|
|---|---:|---:|---:|---:|
|工人动作一致率|11,471|56.26%|56.80%|55.64%|
|实际种树时同样停留|250|60.40%|60.80%|50.80%|
|实际夺树时同样停留|84|95.24%|95.24%|95.24%|
|种树员向最近敌树靠近时方向一致率|1,507|55.47%|57.13%|65.10%|

首版未训练的工人动作一致率为 44.62%。停留夺树在纯规则下已有 95.24% 一致率。走到树前和判断种树时机仍有差异，方向一致率无法直接判断行动价值。下一轮建议保留 G4 的预训练策略、估值初始参数和候选生成，利用已有高水平对局和 G4 的败局选择分叉点，比较不同防守、种树和回库计划之后 10、20 步与终局的全队净收益。先只微调现有估值或排序参数，保持原搜索预算及 10 MB 限额。两批 G5.1 的测试布局后续只能作开发数据，新版重新留图。

## GPU 速度对照

[独立计时](evidence/speed.json) 使用相同网络初始化、96 张相同地图、每局 50 步、训练小批量 1,024，CPU 和 MPS 交替计时，预热各一次后取六轮中位数。两端都实时采样，各轮轨迹可能因浮点差异发生变化。地图初始化和最终文件压缩不计时。

|设备|对局模拟含策略前向|PPO 更新|整批|
|---|---:|---:|---:|
|CPU|0.4391 秒|0.8783 秒|1.3165 秒|
|Apple GPU|0.4718 秒|0.4846 秒|0.9612 秒|

训练端显式选择 MPS，禁用算子自动回退。环境转移、可见视野处理、采样和优势递推仍在 CPU 上执行。单文件推理和正式对局使用 CPU。

## 复现

在仓库根目录使用 Python 3.12、NumPy 1.26.4、PyTorch 2.5.1、jsonschema 与 C++17 编译器。只从参数重建单文件时仅需标准库。使用空目录保存复现实验结果。

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
export G51_KERNEL="$PWD/arena-runs/g51-reproduction"
mkdir -p "$G51_KERNEL"
clang++ -O3 -ffp-contract=off -std=c++17 -shared -fPIC genesis/kernel.cpp -o "$G51_KERNEL/kernel.so"
python3 genesis/g51/export.py genesis/g51/evidence/policy.npz "$G51_KERNEL/Genesis-G51.py"
python3 genesis/g51/test_g51.py
python3 genesis/g51/check_sim.py "$G51_KERNEL"
python3 genesis/g51/league.py genesis/g51/evidence . --verify
python3 genesis/g51/analyze.py genesis/g51/evidence --verify
python3 genesis/g51/economy.py genesis/g51/evidence --verify
python3 genesis/g51/retention.py genesis/g51/evidence --verify
python3 genesis/g51/agreement.py genesis/g51/evidence --verify
python3 genesis/g51/export.py genesis/g51/mps/policy.npz "$G51_KERNEL/Genesis-G51-MPS.py" --protect
G51_DATA=genesis/g51/mps python3 genesis/g51/test_g51.py
```

以下命令用于重新训练。先将八个历史交付文件按 [对手路径和 SHA](league.py) 放在环境变量 CARBON_POOL 指向的目录下。重跑时，依赖真实耗时的对手搜索和处理器的数值差异可能改变行动。原始对手轨迹随实验保存，核对已归档的训练更新无需重新运行对手。

```sh
python3 genesis/g51/learn.py "$G51_KERNEL" 120 96
python3 genesis/g51/league.py "$G51_KERNEL" "$CARBON_POOL"
python3 genesis/g51/export.py "$G51_KERNEL/policy.npz" "$G51_KERNEL/Genesis-G51.py"
python3 genesis/g51/protocol.py "$G51_KERNEL" "$CARBON_POOL/genesis/g4/Genesis-G4.py"
for job in analyze economy retention ablation
do
    python3 "genesis/g51/$job.py" "$G51_KERNEL"
done
```

GPU 版使用另一个空目录及同一个编译内核。以下命令需要支持 PyTorch MPS 的 Mac。已归档的两版评测可直接重放，运行各分析脚本时将目录改为 `genesis/g51/mps`。用原始训练对抗日志复核浮点权重的逐字节哈希需要相同的 PyTorch 和计算后端。

```sh
export PYTORCH_ENABLE_MPS_FALLBACK=0
GPU_RUN="$PWD/arena-runs/g51-mps-reproduction"
mkdir -p "$GPU_RUN"
cp "$G51_KERNEL/kernel.so" "$GPU_RUN/"
python3 genesis/g51/speed.py "$GPU_RUN"
python3 genesis/g51/learn.py "$GPU_RUN" 96 128 --device mps --seed 6351867 --first-map 635200000 --batch 1024
python3 genesis/g51/league.py "$GPU_RUN" "$CARBON_POOL"
python3 genesis/g51/export.py "$GPU_RUN/policy.npz" "$GPU_RUN/Genesis-G51-MPS.py" --protect
python3 genesis/g51/protocol.py "$GPU_RUN" "$CARBON_POOL/genesis/g4/Genesis-G4.py"
for job in analyze economy retention ablation agreement
do
    python3 "genesis/g51/$job.py" "$GPU_RUN"
done
```
