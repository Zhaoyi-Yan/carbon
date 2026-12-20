# Genesis G6 复盘

[2026-12-20 线上复盘](online/README.md) 分析对豆神 v2.5 pro 的逆转局、九条重新决策分支和榜首终局同时入库的行为。以下保留开发时的本地结论。

G6 在 20 张新地图上换边对 G4 得到 **25 胜 15 负**，平均分差 **+190.25**。未满足稳定晋级条件，保留在实验分支，G4 仍为基线。未上传官网。详见 [前十名打法与线上 G4 的缺口](STYLES.md)。

## 候选与冻结协议

继承 G4 的 Orbit-V2 初始策略、可见信息追踪、联合行动候选、对手模型、价值排序系数、深度和时间预算。只替换 G4 细化搜索中的 479,051 参数网络。该网络同时给出工人行动、招募和三个时间尺度的价值估计。[构建器](delivery6.py) 保留原有来源说明并替换压缩权重。PyTorch MPS 用于训练，交付在 CPU 上运行。

|文件|字节数|SHA-256|
|---|---:|---|
|Genesis-G4.py|9,969,371|`3c30a01c041f4ebd1bcb856199f1c0c9b112926128424d236ba2686ac56ddd8d`|
|Genesis-G6.py|9,969,525|`694c67b227cf9ad027d376eb6778203d8f33f88e4c6e97844ec3a49723bff075`|

[冻结协议](evidence/schedule.json) 对照标签 `carbon-baseline-genesis-g4`，提交 `c7f76304c55af528f0f4fc9d846d19ad00cca354`。运行前锁定文件、地图种子和初始布局。对照回放、分叉、历史评测和训练清单核对新图。晋级需要 40 局都正常打满 299 步，总计至少 27 胜，两个座位均超过 10 胜，至少 15 张图两局合计领先，均值为正，候选无慢步。

## 换边评测

[全部行动及现金](evidence/actions.jsonl.gz)、[逐局数据](evidence/results.json)、[分阶段账目](evidence/review.json) 均保留败局。40 局全打满，双方无异常、无慢步。

|座位|胜负|场均分差|累计入库差|树净收益差|招募资金差|
|---|---|---:|---:|---:|---:|
|0|14–6|+345.71|+103.24|+221.47|+21.00|
|1|11–9|+34.79|+116.82|−101.53|+19.50|
|合计|25–15|+190.25|+110.03|+59.97|+20.25|

7 张双胜、11 张各胜一局、2 张双败。两局合计领先 13 张。按地图整体重采样 50,000 次，胜率的 95% 百分位区间为 47.5% 至 75.0%，场均分差为 −152.05 至 +485.07。样本尚不足以确认稳定优势。每张地图的两个座位一起抽样，区间不能用来预测线上排名。

|阶段|阶段现金差变化|入库差|树净收益差|招募资金差|
|---|---:|---:|---:|---:|
|开始至 100 步|−37.85|−86.33|+49.22|−0.75|
|100 至 250 步|+260.00|+209.81|+26.19|+24.00|
|最后 49 步|−31.89|−13.45|−15.44|−3.00|

主要收益出现在中盘。末段 1 号位还丢了 63.78 分，其中入库少 51.98。0 号位同期现金差基本不变。两个座位的整局入库差接近，树净收益差的方向相反。座位效应仍需要新图复核。树净收益按现金变化扣除入库和招募估算，包含树木投资及夺树成本、碰撞结算和舍入残差。

- 种子 316513013 两局分别 −401.97、−77.59。前 100 步平均领先 248.81 分，100 到 250 步树净收益少 256.86，终盘入库再少 235.19。
- 种子 1490336594 两局分别 −2,304.58、−2,146.30。前 100 步平均已落后 1,204.65 分，其中树净收益少 845.90。这张图需要检查开局投资和树权变化。
- 八局并发，G6 每步平均 547.51 毫秒，最大 828.85 毫秒。G4 平均 547.61 毫秒，最大 842.45 毫秒。[独立观测流](evidence/memory.json) 加载 1.05 秒，299 步峰值内存 330.47 MiB，最慢 608.89 毫秒。

## 网络与分叉实验

1. [G4 浮点权重](evidence/g4-float.npz) 以原方案量化后，和 G4 交付网络逐字节相同。第一轮用最新公开快照去掉重复地图、G4 对局和非目标座位后，选用 22,425 个前二十决策微调。见 [训练日志](evidence/training.json) 和 [数据分组](evidence/manifest.json)。
2. 根据 [前十训练集分析](evidence/leaders.json)，用两份快照的 100 个前十训练座位、29,900 个决策做同预算对照，二者都直接从原 G4 权重开始。相同的采样顺序、8 种对称变换、历史遮蔽、学习率和 4 个训练轮次。等权版本使用原工人交叉熵。加权版本给携带至少 70 碳的采集员权重 1.85，最后 49 步普通工人权重 1.55，同时满足时权重 3。每批按总权重归一化。未强制工人多采、回家或拦截。
3. 使用 13 个前十验证座位上的综合预测误差选版本，综合工人、重载、终局、招募和价值误差。最终用加权版。24 个测试座位上等权版略好，额外加权能否提升对战胜率仍未确认。回放分组曾用于前代研究，属于离线诊断，最后独立检验使用 20 张新图。[分组、选择指标和测试记录](evidence/transport.json)。
4. [88 个本地分叉](evidence/forks.jsonl.gz) 来自对 V2 的 8 局败局与 32 局赢局。另从 [9 局公开败局](evidence/online.jsonl.gz) 每局挑选 5 个局面，共 [45 个线上起点](evidence/online-forks.jsonl.gz)。初始地图来自原回放，训练时只向策略提供正常视野。线上起点按历史失分区间和最后 20 步选取，存在选择偏差。每对固定同一对手首步，己方保留原行动或改用另一项可行方案，后续 G4 和 V2 分别依观测重新决策。线上后续对手由 V2 代理。分叉保留可见历史，在双方分支都清空未记录的对手预测评分。每对推演 20 步并记下 10 步和 20 步现金，279 步起点以实际终局结算。
5. [排序器](fit6.py) 在模拟时仅使用起点可见信息和模型预测的续局，目标来自真实分叉。20 步时若未终局，给未结算经济价值 65% 的估计折现。89 个训练对、22 个验证对、22 个留出对按地图隔离。新系数在验证集改善，留出组却让分差预测平均绝对误差从 221.07 升至 270.93，方向命中从 9/22 降到 8/22。该结果用于否决新排序器。保留 [训练数据](evidence/features.jsonl.gz) 和 [系数记录](evidence/calibration.json)，最终交付沿用 G4 的排序和搜索代码。

|量化版本|验证综合误差，低为好|测试综合误差|工人动作一致率|重载动作一致率|未来 10 步分差 MAE|
|---|---:|---:|---:|---:|---:|
|原 G4|0.78293|0.73000|76.76%|80.01%|155.87|
|新快照前二十|0.79378|0.73359|76.70%|79.63%|151.46|
|前十等权|0.76697|0.71704|77.11%|80.29%|146.46|
|前十加权 G6|0.76487|0.71905|76.96%|80.25%|145.72|

## 构建与核验

使用 Python 3.12、PyTorch 2.5.1、NumPy 1.26.4 和 jsonschema。从仓库根目录执行。G6_G4 指向按 [G4 说明](../g4/README.md) 构建的单文件，无需重新训练或联网就能生成 G6。

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
export G6_G4="$PWD/arena-runs/g4-verify/Genesis-G4.py"
export OUT="$PWD/arena-runs/g6"
mkdir -p "$OUT"
python3 genesis/g6/delivery6.py genesis/g6/evidence "$G6_G4" "$OUT/Genesis-G6.py"
python3 genesis/g6/test_g6.py
python3 genesis/g6/fit6.py genesis/g6/evidence "$G6_G4" --verify
python3 genesis/g6/arena6.py genesis/g6/evidence --verify
python3 genesis/g6/review6.py genesis/g6/evidence --verify
```

## 重跑研究

重新训练需要两份公开原始回放、G4 训练时的特征目录和支持 MPS 的机器。公开仓库滚动替换快照，旧提交可能失效。参考 [来源和口径](STYLES.md)。将 OLD 指向旧快照，OLD_FEATURES 指向 G4 的特征目录，V2 指向对应交付文件。将新快照放入空实验目录的 early 子目录。把现成的 panel 和 manifest 放入 OUT 后可跳过再次获取榜单。

```sh
export PYTORCH_ENABLE_MPS_FALLBACK=0
cp genesis/g6/evidence/{panel.json,manifest.json,g4-float.npz} "$OUT/"
python3 genesis/g6/public6.py "$OUT/early" "$OUT/board.json" "$OUT" "$V2"
python3 genesis/g6/leaders.py "$OUT" "$OLD" "$OUT/early"
python3 genesis/g6/tune.py "$OUT" "$G6_G4"
cp "$OUT/network.xz" "$OUT/fresh20.xz"
python3 genesis/g6/transport.py "$OUT" "$OLD_FEATURES" "$OLD" "$G6_G4"
python3 genesis/g6/forks6.py "$G6_G4" "$V2" "$OUT"
python3 genesis/g6/official.py "$G6_G4" "$V2" "$OUT" "$OUT/early"
python3 genesis/g6/fit6.py "$OUT" "$G6_G4"
python3 genesis/g6/delivery6.py "$OUT" "$G6_G4" "$OUT/Genesis-G6.py"
python3 genesis/g6/arena6.py "$OUT" "$G6_G4" --freeze
python3 genesis/g6/leaders.py "$OUT" "$OLD" "$OUT/early" --all
python3 genesis/g4/check_time.py "$OUT/Genesis-G6.py" "$FIXTURE"
python3 genesis/g6/arena6.py "$OUT" "$G6_G4"
python3 genesis/g6/review6.py "$OUT"
```

FIXTURE 的生成见 G4 说明。对手和候选均按实时时间截断搜索，重新生成对局或重新训练时结果会有差异。核验历史实验请使用归档的参数和轨迹。
