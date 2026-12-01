# 两位同学的上手页：用 offline672 跑 CAPS-IQL 和 GDCBF

第一项任务是**从头训练一个短训权重，再用另一个进程加载它，让它自己在 MetaDrive 开三回合**。不用 REF、FUSION 接管、DSRL 数据或作者预训练权重。这一步不比较论文性能。

## 共同准备（已有 main 的同学）

在自己的 `fusion-baselines` 仓库根目录执行：

```bash
git status --short --branch
git switch main
git pull --ff-only origin main
conda activate fusion-baselines-v1
python -m baseline672.data verify
```

如有个人改动，不要为了更新而 reset；先在自己的分支保留工作。如果之前只克隆了代码、没下载数据，按 [README 第 2 节](../README.md#2-下载数据) 下载并解包。已经验证过的数据和原 conda 环境均可复用；这两个适配不增加第三方依赖。

## 同学 A：CAPS-IQL

```bash
python -m baseline672.caps_iql --output output/caps-iql-smoke.pt --steps 12 --batch-size 512 --heads 4 --cost-limit 0.05 --seed 1 --device cpu
python -m baseline672.drive --algo caps-iql --checkpoint output/caps-iql-smoke.pt --scene O --traffic-density 0.2 --seed 940000 --episodes 3 --cost-limit 0.05
```

训练共用一个状态编码器的多个**策略头**，并分别学习奖励和负代价的 IQL 价值。上面的四头示例包含奖励头、两个折中头和负代价头；省略 `--heads` 时为两头。部署时各头对当前状态给出动作，选择估计代价低于预算的动作中估计回报最高的；如果没有一个符合条件，选择估计代价最低的，**不是固定切到最后一个头**。

`--cost-limit 0.05` 是**整回合原始事件代价的预算**，是跑通用的示例，不是 REF 阈值、每步 0.05 或承诺事故率 5%。设剩余预算为 B、剩余步数为 n，比较估计代价时的上限为 `max(B,0) * (1-gamma^n) / ((1-gamma)*n)`；例如 gamma=0.99、n=1000 时初始上限约 0.005。预算只在执行动作后扣除实际 cost，并在新回合重置。数据在第一次事故后就结束，因此事故前累计已花预算一直为 0，但剩余步数和各头给出的动作/代价仍会变化。想检查选头对预算是否敏感，可在**同一权重、同一评估种子**上仅更改驾驶命令的 `--cost-limit`，不需要重新训练。

验收：每回合 JSON 中的 `policy_metrics.head_counts` 之和等于 `steps`；`fallback_rate` 是没有候选通过当步预算的比例，**不是事故率**。

## 同学 B：GDCBF

```bash
python -m baseline672.gdcbf --output output/gdcbf-smoke.pt --steps 12 --batch-size 512 --seed 1 --device cpu
python -m baseline672.drive --algo gdcbf --checkpoint output/gdcbf-smoke.pt --scene O --traffic-density 0.2 --seed 940000 --episodes 3
```

这是作者 MetaDrive 的 **smooth** 变体。扩散策略每步生成 16 个二维动作（5 步去噪）；每个动作由两个目标屏障网络估计风险，先取较大的估计，再从 16 个动作中选该值最小的一个。它运行的是自己的策略，不是给 FUSION 外挂一个紧急制动器。原始 cost=0/1 **只在训练屏障时**映射为 −1/+25；屏障零点不代表事故概率。不要传 CAPS 的 `--cost-limit`，也不要把 −1/+25 写回数据集或计入闭环事故代价。

验收：看 `policy_metrics.candidates_per_step`（默认 16）、`feasible_candidate_rate`（存在候选使两个目标屏障输出均不大于 0 的步数占比）和 `selected_barrier_mean`。这些是网络判断，**不是**环境确认的安全比例。

## 两种方法必须保持一致的口径

| 项目 | 约定 |
|---|---|
| 样本 | 原始 472 条人工 + 200 条 FUSION；141,345 个真实转移，**均匀按转移**抽样，不使用 Safe BC 的安全筛选；事故前的正常步 cost 仍为 0。 |
| 真实代价 | 77 次碰撞 + 38 次离路，只有首次事故那一步 cost=1；556 次成功和 1 次超时不算事故。勿将接近、制动、路程或 `done` 当 cost。 |
| 时序 | 同轨迹 `(states[t], actions[t], rewards[t], costs[t], states[t+1])`。成功或事故是真终止，不跨 reset；超时只截断，两种方法用记录的末帧继续估值。 |
| 接口 | 两者训练和部署都只读当前 `state35`，不是世界模型的 Safety35，也不使用 BEV/LiDAR；输出 `[转向, 油门/制动]`，每维在 [−1,1]。 |
| 日志 | 训练同名 `.metrics.csv` 保存 loss 和累计抽到的 `positive_draws`（重复抽样也计数）。闭环每回合报告原始 `reward`、事故 `cost`、环境 `env_cost`、`outcome`、种子、步数和权重 SHA256。比较实际事故看 `outcome`/`cost`，不要看训练 loss 或屏障标签。 |

两组命令中的 `--steps` 均指梯度更新次数，不是回合数。短训首个 batch 可能抽不到正例。两套部署权重和 CSV 不覆盖已有文件，重跑换个输出名即可；当前 checkpoint 用于驾驶，不支持从该文件恢复优化器继续训练。本机有图形桌面时，驾驶命令后加 `--render` 可看原生窗口。先把一次训练 CSV、三行回合 JSON 和 `git rev-parse --short HEAD` 发回来；正式训练预算、调参集和最终闭环种子另行统一。

## 上游依据与本仓库改动

- CAPS-IQL：参照 [AAAI 2025 论文](https://arxiv.org/abs/2412.18946) 及[作者的 IQL 训练和选头实现](https://github.com/yassineCh/CAPS/blob/f578c22d1ef43e5cfd400779bac9becb98b33733/osrl/algorthims/capsiql.py)。本地[实现](../baseline672/caps_iql.py)使用负代价 Q、优势加权的策略头和剩余预算选头；保留奖励缩放 0.1，代价缩放为 1。部署使用各头的均值动作，训练以单位方差的高斯负对数似然（去掉无梯度常数）拟合记录动作。
- GDCBF：参照 [IJCAI 2026 论文](https://ijcai.org/proceedings/2026/470)及[作者的 MetaDrive 实现与配置](https://github.com/AyanRoy24/GDCBF/tree/ead3712adcbc9123781b07e006704178d58753d9/Metadrive)。本地[实现](../baseline672/gdcbf.py)使用 PyTorch，以复用现有环境；训练时奖励目标的门控取在线双屏障的较小值，部署选动作取目标双屏障的较大值，两者不同。按本数据集离线轨迹回报极差计算奖励缩放；状态标准化只拟合离线当前帧，下一帧和部署使用 checkpoint 中的同一套均值/标准差。**与作者代码的一个明确差异**：真正终止的转移用其有符号事件标签作为吸收边界，不再用成功/事故后的不可执行动作估计屏障；仅超时则保留后继估计。

这是针对本数据集的实现，不是作者发布的权重、JAX 与 PyTorch 的逐数值复现或原论文排行榜结果。数据适配、两个策略的决策规则和 checkpoint 回读可用 `python -m pytest -q tests` 检查。
