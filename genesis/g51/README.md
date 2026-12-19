# Genesis G5.1 开局扩张实验

本轮保留 G4 作为本地基线。G5.1 在新图换边对局中 0 胜 40 负，未晋级。第二个随机初始化的 GPU 候选增加护树分工，评测中。未上传排行榜。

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
