# yan-QQ-Orbit · 2026-12-19

Carbon 大模型榜实验。上一轮完整 v9 开局消融已在 `fc747ae` 停止。这轮换网络和决策方法，v9 只当冻结对手。实验分支不改主力、标签和其他项目。

## 起点

北京时间 15:23 的[官网榜单](https://117.72.210.134/api/leaderboard)见 [board.json](board.json)。Daoloth 第 1，3129.4 分，.豆神 v2.5 pro 第 2，稍后两者换位。yan-QQ-v9 第 59，2279.6 分，yan-QQ-v10 第 77。按大模型榜内名次计算，最高的公开源码是第 24 的 [Kailang 的 kailang-heavy-v6](https://117.72.210.134/source/c93ca0d141495ae1301b5ccf9367efa1)，2574.2 分。没有前两名的可执行文件。

[scan.py](scan.py) 从官网 compact matches 与 summary 合并事件分页，用 order 对齐策略身份。快照包括可取的 v9 最近 11 局，以及当时榜首最近 20 局（同一对手名最多四局）。[逐局记录](official-games.json) 含 1 局 84 步提前结束，以下均值只算双方 DONE 且打满 299 步。

|对象|场数|本方 / 对手阵亡携碳|本方 / 对手入库|
|---|---:|---:|---:|
|yan-QQ-v9|11|3009 / 406|6659 / 9120|
|Daoloth|19|620 / 1711|7303 / 6837|

阵亡携碳按阵亡前的载量累计。碰撞中的碳可能归对方、树或基地，不能把它直接视为丢分。入库按 credited_side 统计。对手、地图和赛程均不匹配，以上只用来选要验证的机制。

## 策略来源与改动

[build.py](build.py) 校验原始字节并保留公开网络的参数、推理、观测与历史编码、碳估计、快速模拟、贪心解码和经济估值。上游文件来自 Kailang，原注释还注明公开回放及规则引擎。仓库保存我们的构建脚本和全部新增源码，避免重复分发第三方大体积权重。生成的单文件已内嵌权重，比赛过程无需下载。遵照[参赛指南](https://117.72.210.134/static/agent-guide.md)在单文件注明来源。

[policy.py](policy.py) 替换候选生成、应对选择、搜索和入口。

- 双方分别做两种方向的网络推理，映回棋盘后合并。用联合分配同时处理招募、走位和基地占位，过滤落点冲突。另保留一批指向预计运输路线的拦截方案。拦截加分只用于生成提案。
- 每个方案与同一个贪心行动比较。对手用最可能行动和一个在争夺区变化的备选行动，只有一个可信行动时就只测一个。每条分支上双方都重算后续动作，最多前推六步。两种应对下的相对收益分别加权 57% 和 28%，较差的再占 15%。
- 给定相同深度，合并经济差和双方视角的神经估值，越接近结束越降低神经估值权重。真正到达终点的分支只看实际资金差。搜索按整层截断，机器速度可能影响可用深度。
- 局限包括对手后续仍由轻量模型代打，碰撞威胁只是估计，且模拟不覆盖平台异常结束和所有提前淘汰情形。结果只说明这套组合在本地对特定版本的表现，无法拆出每一项贡献。

## 冻结与复现

- v9 用标签 `carbon-baseline-yan-qq-v9` 指向的 `e97a386b290a1727f26331470094ab57cd452948` 的 `yan-v8-own-prior.py`，SHA-256 `83bc00ca52ba42ece876830649c9bc488105e763179b62018558f555bb94fa9c`。与线上版本对应依据维护者说明。
- kailang-heavy-v6 原始响应含 CRLF，SHA-256 `913703805ff3332f203d2ab9752a1b29b4e95928715d160cb525651c2a124943`。
- Orbit 单文件 9,404,333 字节，SHA-256 `16c89c5bae22499b0acd4464c0f96c32eb7426cdbb505a3c850c33ebf3b0bdfd`。
- 本地环境为 macOS、Python 3.12、NumPy 1.26.4、PyTorch 2.5.1，使用仓库自带 Carbon 引擎和每方独立进程。官网 Linux CPU 的实际耗时仍须看线上。
- 初筛 816401–816404 对 v9，冻结不调参。复测 817611–817616 对 v9，独立对照 817501–817506 对公开原版。每张地图换边，复测与对照各四路并行。两张表均保留败局和无效局。仅当两边都正常打满时，整对才进入比较。两次出现同一地图的结果有关联。

在仓库根目录、新的空输出目录中执行以下命令。比赛结果受运行时间影响，重跑不能保证逐步相同。也可以把下方 evaluate.py 的输入替换为仓库保存的 .jsonl.gz 重放核验。

```sh
D=experiments/carbon-rebuild
R="$(mktemp -d)"
git show carbon-baseline-yan-qq-v9:yan-v8-own-prior.py > "$R/yan-QQ-v9.py"
curl -fsSL https://117.72.210.134/source/c93ca0d141495ae1301b5ccf9367efa1 -o "$R/kailang-heavy-v6.py"
python "$D/build.py" "$R/kailang-heavy-v6.py" "$R/yan-QQ-Orbit.py"
python "$D/test_orbit.py" "$R/kailang-heavy-v6.py"
python -m unittest discover -s tests
play_carbon_batch() {
    name=$1
    baseline=$2
    kind=$3
    shift 3
    python scripts/selfplay.py --candidate "$R/yan-QQ-Orbit.py" --baseline "$R/$baseline.py" \
        --jobs 4 --seeds "$@" --record-actions --output "$R/$name.jsonl"
    python "$D/evaluate.py" "$R/$name.jsonl" "$R/yan-QQ-Orbit.py" "$kind" "$@"
}
play_carbon_batch screen yan-QQ-v9 v9 816401 816402 816403 816404
play_carbon_batch holdout yan-QQ-v9 v9 817611 817612 817613 817614 817615 817616
play_carbon_batch public kailang-heavy-v6 public 817501 817502 817503 817504 817505 817506
```

## 近距离动作模型

另取[官方公开回放库](https://github.com/JUZI1/carbon-league-replays)快照 `f17061d5ebbb004a7948ce448fff532f1637e3b7`，400 局中有 173 局包含大模型榜前 20 且双方正常打满，共 235 个目标座位。按比赛 ID 的 SHA-256 取模 5 分组，42 局 55 个座位留作验证，其他训练。没有按胜负筛选。快照滚动覆盖，未来需要对应原始回放才能重做训练，保存[切分清单](manifest.json)和独立模型参数 head.npz。上游大网络历史训练集未披露，无法验证与其训练集独立。

[train.py](train.py) 训练 12 轮，两层小网络只用公开棋子、树、资金、位置历史等特征，在与对手距离不超过两格时预测五种行动。304,583 个训练样本、93,968 个验证样本。[compare.py](compare.py) 站在另一方的合法观测视角，每 10 步取一次对手动作，共对比 9,416 个样本。主网络准确率 82.53%，混合 25% 小网络降至 81.98%，平均负对数似然从 0.503 升到 0.511。重载与轻载合计的非空采集员子集从 84.00% 到 84.24%，不足以支持改动。详见 [predictions.json](predictions.json)。这份新训练的小模型没有装入本轮参赛文件。

```sh
python "$D/train.py" "$SNAPSHOT" "$R"
python "$D/compare.py" "$R/kailang-heavy-v6.py" "$SNAPSHOT" "$R"
python "$D/transport.py" "$SNAPSHOT" "$D"/*.jsonl.gz
```

[transport.py](transport.py) 用同一口径按前后帧统计载量至少 100 的工人抵达己方基地、遭遇和阵亡次数。仅计已有工人，抵达时载量取上一步，和含缴获的实际入库有区别。快照的 rank1 和 rank2 指 15:23 取数时的名次。

## 冻结文件结果

|批次|完整地图|计入战绩|场均分差|两边合计正分差地图|
|---|---:|---:|---:|---:|
|[初筛 v9](screen.json)|4|8 胜 0 负|+6168.05|4|
|[新图 v9](holdout.json)|4|8 胜 0 负|+7777.07|4|
|[公开原版](public.json)|5|9 胜 1 负|+1120.27|5|

复测中断时共落盘九局。817615 只完成一边（0 号位 +7906.11），817616 未落盘，均不计入完整换边结果。重放这份部分归档需给 evaluate.py 加上 `--interrupted`。公开对照里 817501 的 1 号位输 147 分。817506 的 0 号位在第 171 步提前取胜，另一个出生位打满获胜，整对排除。各组 .jsonl.gz 保存全部已落盘的动作与逐步资金。上述均为本地成绩，不能推断线上名次。
