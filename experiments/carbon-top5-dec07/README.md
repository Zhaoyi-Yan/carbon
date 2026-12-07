# 捕碳联赛前五挑战 · 2026-12-07

线上参考为 yan-QQ-v9（公开 ID `0f9896ed3dc3cd7bfad29fe2dd38d6fb`）。其交付文件是 `carbon-baseline-yan-qq-v9:yan-v8-own-prior.py`，Git 对象来自 e97a386b，SHA-256 为 `83bc00ca52ba42ece876830649c9bc488105e763179b62018558f555bb94fa9c`。线上映射来自维护者确认。12 月 7 日首次取榜时其重榜排名 19，积分 2671.73，第五名 3108.18。

## 候选

* interception 在完整 v9 的最终动作上做一次碰撞检查。它用 RyanX-Monster-V6 的公开行动学习敌方采集员在五个可达格上的概率。如果原路线有明确的重载损失风险，或有高价值缴获机会，再考虑改走。保留已计划的友军交接、基地招募以及载货入库。
* grove 在完整 v9 的中盘树数落后或接近时，用 Athena 的公开行动为种树员选择落点。只采纳高置信度改动，保留已经计划的夺树及已占用落点。两版各自从线上 v9 构建。

* pursuit 从完整 v9 构建，沿用 interception 的采集员预测器，再允许一名低载采集员提前一至两回合拦截重载运输或威胁夺树的种树员。第一步保留友军落点、敌方基地和当前采集收益的约束。

每版首次自对战对手都是上一段指定的同一文件。筛选使用 4 张新图，每图两个出生位。通过要求是完整对局胜场过半、总分差为正，且多数地图的两席合计分差为正。通过后自动复核 8 张独立新图，同样的标准外，还要求两个出生位各自的总分差都为正。种子由 `play.py` 中预先写定的版本、阶段和序号用 SHA-256 生成。异常对局保留原始记录；缺席位先成对重跑，汇总取每张图每席第一次正常打满 299 步的结果。筛选和复核不混用。

## 训练与回放

官方回放快照为 [180cecc](https://github.com/JUZI1/carbon-league-replays/tree/180cecc1485cc7ffa8ef87f665b178b515a4c1f0)。输入清单在 `replay-index.json`，每局记录公开策略、座位、结果和 gzip 摘要。按初始布局分组后留出测试集，整局只进入一个集合。采集员特征只使用双方公开单位和树木资料。种树员额外使用自己所在座位的局部碳观测。完整初始碳图只用于离线划分数据。训练使用本机 Python、NumPy 和 PyTorch，权重已随附。

`results/replay-collisions.json` 按双方实际行动区分抢夺、友军交接、平手与其他移除，仅统计载荷至少 100 的采集员。`results/replay-backtest.json` 进行一步反事实换招，固定对手实际回复，不重演剩余对局，原策略偏好取中性值。两列分别是被敌方夺走、从敌方夺得的货物。10 场留出 RyanX-V6 对局重算的是其对手的选择。5 场 v9 对局来自同一官方快照。

## 复现

在仓库根目录运行以下命令。给 `fit.py` 和 `build.py` 都加 `--planters` 可生成 grove。构建 pursuit 时用采集员权重并给 `build.py` 加 `--pursuit`。适配器所用框架与基线相同。自对战脚本需要本地官方裁判的 Python 依赖。

```sh
d=experiments/carbon-top5-dec07
git show carbon-baseline-yan-qq-v9:yan-v8-own-prior.py > /tmp/yan-QQ-v9.py
python "$d/fit.py" "$d/replay-index.json" /path/to/official-snapshot
python "$d/build.py"
python "$d/play.py" "$d/yan-v10-contested.py" /tmp/yan-QQ-v9.py --name interception --jobs 3
```

interception 筛选 5 胜 3 负，场均分差 +140.73，四图中两图双席合计领先，第二席合计 −539.01，未过晋级门槛。grove 和 pursuit 按相同门槛依次启动，使用彼此独立的新图。逐局原始对战结果与阶段统计位于 `results/`。

带 `--referee` 的一步回测会在每个改动局面先用官方裁判重放历史原动作，并核对双方现金差、在途货物差、两类工人数差和树数差。结果中的 `referee_delta` 依此次序报告替代动作相对原动作的变化之和。后续回合仍沿用历史局面，各项不能解释为一局的最终增益。
