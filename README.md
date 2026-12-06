# alphaTank V2.5

在迷宫里躲开反弹的子弹，和神经网络坦克单挑，或加入最多 9 辆坦克的混战。[在线试玩](https://xuem2007.github.io/alphaTank-v25/)

下载并解压仓库后，双击根目录的 `index.html` 即可离线游玩。选择「玩家 vs 神经网络训练」开始单挑，用方向键或 WASD 移动、转向，空格开火。选择「人类加入」可以参加多人混战。

## 目录

| 路径 | 用途 |
| --- | --- |
| `index.html` | 内嵌 V2.5 模型的单文件游戏，浏览器直接运行 |
| `web_arena/` | 游戏引擎、脚本对手和独立的脚本 AI 竞技场 |
| `tt2_universal/` | 神经网络、Python 与 Node.js 对战环境、PPO 训练、评估及网页导出脚本 |
| `weights/best_ppo_v25.pt` | Stage 5B 九人混战模型，保留完整推理参数 |

## 本地运行

只玩网页版时，打开 `index.html` 即可。查看脚本 AI 竞技场时，可在仓库根目录运行 `python web_arena/server.py`，再打开 [本地竞技场](http://127.0.0.1:8765/)。

运行模型工具需要 Python 3.11 和 Node.js。在仓库根目录执行以下命令，可以安装 Python 依赖并核对网页中的模型。

```shell
python -m pip install -r requirements.txt
python -m tt2_universal.export_web_nn_v25 --verify
```

运行一轮 CPU 对战评估可以使用下面的命令。结果写入 `tt2_universal/reports/phase5_v25/`。

```shell
python -m tt2_universal.eval_ppo_v25 --checkpoint weights/best_ppo_v25.pt --opponent_pool gpt62_duel --games_per_mode 1 --workers 1 --device cpu
```

从发布权重继续训练时，给 `train_ppo_v25` 传入 `--init_v25_checkpoint weights/best_ppo_v25.pt`，训练器会新建优化器。重现 V1 的历史实验需要另备对应的旧权重、诊断脚本和回放输入。
