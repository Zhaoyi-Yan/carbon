# 实验版本复现

此目录保留开发候选。每局完成或超限状态见逐局数据，晋级结论见本轮报告。

各补丁均从冻结的 `tanks-v3` 单文件生成。逐局记录中的 `candidate`、`baseline`、`filler` 对应源文件名，`sha256` 用来验证文件字节。两人局的 filler 不出场。多人局中，指定对手位于与候选相隔半圈的座位，其余座位使用 filler。公开的 Tempest-T5 初始型号为弹幕型，与本地裁判设置相同。

从仓库根目录运行以下命令可重建任一补丁对应的候选，示例使用 `type-as`。默认初始弹幕型和准备阶段换型与正式赛提交方式一致。

```sh
git show tanks-v3:experiments/tanks/yan_tank_v3.py > /tmp/yantank-v3-base.py
patch -s -o /tmp/type-as.py /tmp/yantank-v3-base.py < experiments/tanks/research/top-five/type-as.patch
shasum -a 256 /tmp/type-as.py
```

`dev` 做单因素对照，`select` 和 `qual` 用于开发选择。换车型的文件名中，`type-as` 表示双人突击、多人轻骑，`type-sa` 表示双人轻骑、多人突击，`type-hh` 表示全重装。`type-sniper`、`type-cruiser`、`type-barrage` 表示全赛道选择该型。开发候选从本方线上 v3 起步。`prior-*` 加入公开回放拟合的走位倾向，树节点与参数包含在各自补丁中。`guard*` 调整预瞄和预判窗口，`press*` 测试对手下一发炮弹的到达时机，`hunt*` 加入绕墙寻敌，`shelter*`、`reserve-*` 测试多人局掩体与缩圈路线。地图、出生位、圈型、全体名次、逐局分差和未计分尝试见本轮数据目录。

外部对照可按结果记录的 SHA-256 复核后重跑。[Tempest-T5 公开策略](https://117.72.210.134/api/tanks/source/deeae96ffeb31c8feb58deb88cac16c6) · [官方 tank-library 示例](https://117.72.210.134/api/tanks/example/tank-library.py)

用官方解码器重训模型时，将清单所列的回放按比赛 ID 保存成 `MATCH_ID.gz`。先从补丁重建 `prior-v3.py`，再运行下列命令。用 NumPy 2.4.2、scikit-learn 1.9.0 验证过重新导出的树表与候选内嵌的树表逐字节一致。

```sh
python fit_prior.py --manifest ../../results/top-five/prior-training.json --reader /path/to/read_replay.py --candidate /tmp/prior-v3.py --replays /path/to/replays --output /tmp/combat-trees.json
```

日志中的短名 `v4` 是第一份冻结候选 A，`v4b` 是第二份冻结候选 B。两者均有可单独重建的补丁，与 v3 的全部对抗、混合场和外部对照均按文件 SHA 核对。
