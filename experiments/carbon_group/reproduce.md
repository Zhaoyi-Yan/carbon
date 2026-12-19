# 复现

分支从主线 d16f64342a4f09afa5fe7d616ca51ad8b1f3ae2d 出发。在仓库根目录执行命令，使用独立的工作树保存重新导出的结果。

## 直接复算，不需要下载策略

下面的命令使用已提交的完整对局表。运行环境为 Python 3.12 与 NumPy 2.3.5。计算保持双精度。表内每行是一局，训练时只读训练表中采样到的坐标。

```sh
d=experiments/carbon_group
python "$d/checks.py"
python "$d/evaluate.py"
python "$d/extend.py"
```

- games.jsonl 是主试验逐局分差、效用、双方随机种子、席位、指令前缀摘要、地图摘要和局时。panel96.jsonl 是追加的 96 通道对手对照。
- results.json 记录主实验，curves.csv 给出每次更新后的训练及留图均值。extra.json 包括额外的 G8 二元对照、逐步达标数、追加面板以及直接挑选训练均值最高方案的结果。
- capped_mean_games 对未达标者按第 25 步计，故只适合描述截尾分布，不应作为真实平均达标局数。训练达标使用精确的完整训练表期望，只做事后分析，未用来提前停训或调节梯度。

## 重打完整对局

需要本仓库裁判以及 NumPy、jsonschema。已提交的两份对局表不会被覆盖。原文件会在启动搜索前截断加载，双方均不用搜索，32 通道模型直接来自原文件内的 _V6R_BYTES。脚本没有修改原文件。生成时使用 7 个进程，每个进程单线程。不同 NumPy、BLAS 或裁判版本可能引入轨迹差异。

```sh
d=experiments/carbon_group
tmp=$(mktemp -d)
git show e97a386b290a1727f26331470094ab57cd452948:yan-v8-own-prior.py > "$tmp/v9.py"
sha256sum "$tmp/v9.py"
python "$d/collect.py" "$tmp/v9.py" "$tmp/games.jsonl"
python "$d/probe96.py" "$tmp/v9.py" "$tmp/panel96.jsonl"
```

v9 交付文件 SHA-256 应为 83bc00ca52ba42ece876830649c9bc488105e763179b62018558f555bb94fa9c。核对时排除实测 seconds 列。每个方案单独从初始状态进行决策，其他方案不提供未来动作。裁判在同一回合接收双方指令。两个控制器的随机流各自固定。当前实验只度量小网络组合，不是完整搜索对局。

## 复核历史分组

需要已有相关远程历史。只读取两个阶段的旧记录，不作为本次新训练数据。

```sh
tmp=$(mktemp -d)
for a in C C-seed2; do
  mkdir -p "$tmp/$a"
  git show "868a0abe5d840f84614cfa437452e9b0f921b468:analysis/carbon-zero-terminal/$a/episodes.json" > "$tmp/$a/episodes.json"
done
python experiments/carbon_group/audit.py "$tmp"/*/episodes.json
```

## 同容量复核

```sh
d=experiments/carbon_group
python "$d/crosscheck.py"
# 若需要重打对局，先按上文导出冻结 v9 文件。
python "$d/matched96.py" "$tmp/v9.py" "$tmp/equal96.jsonl"
```

crosscheck.py 默认读取已提交的 equal96.jsonl，输出 matched.csv 与 folds.json。后者逐折保留训练门槛、各评估图的期望结果、控制器概率和累计达标数。均匀和直接挑选两个参照没有训练曲线。训练进度定义为相对于初始均匀策略的训练 U 改善除以最优固定组合在同一训练集上的可用改善，可能为负。各折的评估值先平均两席，再平均布局。

提交记录所用的裁判依赖可用下列 SHA-256 复核。
- benchmark.py 为 242f7cc2d675d8dc069533fbfb37a194a66e07c88ff487428ed1da155f754d15
- vendor/zerosum_env/envs/carbon/carbon.py 为 2e1c565ec1e29443b80bdd8b8c5ec0ce0c7f386413be5d85b7406782c7b42bdb
- vendor/zerosum_env/envs/carbon/helpers.py 为 d565afdafd6786cfe5f6a73fd8cdb326b3f6feae234a4f2b8ef774557af3d94e

## 最后一次固定组合验证

```sh
d=experiments/carbon_group
python "$d/holdout_check.py"
# 若需要重打，使用先前已按摘要确认的冻结文件。
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python "$d/holdout.py" "$tmp/v9.py" "$tmp/holdout96.jsonl"
```

holdout_check.py 默认读取提交的 holdout96.jsonl，对每张图先平均两席结果，再抽取 24 张有放回地图，重复 30,000 次求百分位区间。第一次收集启动时 NumPy 过早初始化导致线程争用，尚无完整结果行写出时停止。修正导入顺序，在完全相同的地图、座位和配置上重新执行。
