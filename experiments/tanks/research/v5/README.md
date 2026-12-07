# YanTank-v5 实验候选

每份补丁基于标签 `tanks-v4` 的交付文件，生成包含 `agent` 入口的完整候选。文件名对应逐局记录的 `candidate`、`baseline` 或 `filler`；[摘要](sha256.json)可核验生成文件。

```sh
git show tanks-v4:experiments/tanks/yan_tank_v4.py > /tmp/arena-candidate.py
patch /tmp/arena-candidate.py < experiments/tanks/research/v5/aim.patch
shasum -a 256 /tmp/arena-candidate.py
```

复跑时可从[逐局记录](../../results/v5/matches.jsonl)选择地图种子、人数、候选座位和对手。公开引擎及裁判脚本的 SHA-256 收录在[评测摘要](../../results/v5/summary.json)。在仓库根目录使用以下命令，传入引擎入口及对应的 Python 文件。

```sh
node experiments/tanks/selfplay.mjs "$ENGINE_JS" "$SEED" "$PLAYERS" "$SEAT" "$CANDIDATE_PY" "$BASELINE_PY" "$FILLER_PY"
```
