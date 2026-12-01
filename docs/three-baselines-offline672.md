# offline672：训练三个基线，并让训练好的模型自己开车

三种方法为 **CAPS-IQL、GDCBF (smooth)、LSPC-O**。不使用 FUSION 专家接管、REF、在线微调、DSRL 轨迹或作者权重。均匀抽取本仓库全部 672 条轨迹中的 141,345 个转移。只把首次碰撞或离路记作 cost=1（115 步）；成功和事故不 bootstrap，单纯时限截断仍使用本回合真实末观测 bootstrap，不接到下一回合起点。仿真器稠密的 env_cost 另列，不是训练用的事故标签。

## 训练与加载

在仓库根目录激活已有环境，运行 `python -m baseline672.data verify`。下例不新增依赖；每个输出使用新名字，避免覆盖实验。最后一个参数可换为 cpu。脚本将参数、归一化统计及数据版本写进 checkpoint，训练日志在同名 .metrics.csv 中。

```bash
conda activate fusion-baselines-v1
bash scripts/train_three_baselines.sh caps-iql 1 output/caps-s1.pt cuda:0
bash scripts/train_three_baselines.sh gdcbf    1 output/gdc-s1.pt  cuda:0
bash scripts/train_three_baselines.sh lspc     1 output/lspc-s1.pt cuda:0

python -m baseline672.drive --algo caps-iql --checkpoint output/caps-s1.pt --scene O --traffic-density .2 --seed 972000 --episodes 3
python -m baseline672.drive --algo gdcbf    --checkpoint output/gdc-s1.pt  --scene O --traffic-density .2 --seed 972000 --episodes 3
python -m baseline672.drive --algo lspc     --checkpoint output/lspc-s1-step5000.pt --scene O --traffic-density .2 --seed 972000 --episodes 3
```

有桌面时加 `--render` 即可观看。正式验收可加 `--fresh-env --action-stats --results output/新名字.jsonl`：每条回合单独重建环境，输出初始 state35 和 LiDAR 的联合 SHA-256、实际控制量、reward、事故 cost 和独立的结局（到达/碰撞/离路/超时）。平时只想连续观看时不必加 `--fresh-env`。驾驶时不需要原训练数据。只加载可信的 .pt。

脚本的 GDCBF 配方训练 20k，保存 4 候选、5 个扩散步、额外重复一次末步去噪（M=1）的部署设置。M 不参与训练；若使用早期 M=0 的同一权重，驾驶命令加 `--gdcbf-repeat-final 1` 即可复现此处选法。

LSPC 的脚本训练到 10k 以便观察，但上例加载在开发集选择的 **5k**，而不是最终文件。可选的 `--cost-init .01` 只改变代价网络初值，用于诊断某些种子非负代价 V 停在零的现象，不是默认交付配方。

## 方法差别，以及容易误读的日志

- **CAPS-IQL**：四个策略头单独出动作；在满足剩余预算者中取估计回报最高者，若全不满足则取估计代价最低者，仍执行策略自身的动作。fallback_rate 是走后一个分支的步数比例，不是事故率；0.05 是整回合的原始代价预算，不是每步阈值，也不保证事故率 5%。示例将离线当前状态拟合的均值和尺度同时用于训练和部署。[作者代码](https://github.com/yassineCh/CAPS/blob/f578c22d1ef43e5cfd400779bac9becb98b33733/osrl/algorthims/capsiql.py)
- **GDCBF**：扩散策略生成多组连续动作；每个候选取双屏障较大的分值，再从候选中挑该值最低的动作。屏障显示可行不等于环境实际安全。训练的有符号标签（正常 −1，事故 +25）绝不作为评估 cost。训练器原默认 16 候选、5 步去噪，仍可复现；脚本的训练/采样超参数随权重保存。诊断可单独覆盖候选数或末步去噪重复次数，不要把单候选的对照当作屏障筛选结果。[作者 MetaDrive 实现](https://github.com/AyanRoy24/GDCBF/tree/ead3712adcbc9123781b07e006704178d58753d9/Metadrive)
- **LSPC-O**：奖励双 Q 取小、代价双 Q 取大，用 expectile 拟合 V。可行记录动作以代价优势加权，学习条件 VAE 的重构及 KL；另用奖励优势训练受限潜在动作选择器，梯度穿过解码器但该目标不更新解码器。部署时从这个学习到的潜在策略采样，再解码为实际的转向和油门，不是只从 VAE 先验采样的 LSPC-S。safe_fraction 是离线批次通过 Qc 和 Vc 双门槛的比例，不是部署事故率。原 MetaDrive 门槛为 0.02，可直接通过模块入口设置。[ICLR 论文](https://proceedings.iclr.cc/paper_files/paper/2025/hash/99d27a4939a1dfcdde8394b9137bd885-Abstract-Conference.html) · [作者版本](https://github.com/PrajwalKoirala/LSPC-Safe-Offline-RL/tree/6bad52294101b1b27ad48e42f1966cbf7ea5c8f6)。本仓库按算法独立实现，不分发作者源码。

## CPQ

```bash
bash scripts/train_cpq_minimal.sh warm-tuned 1 output/cpq-s1.pt cuda:0
python -m baseline672.drive --algo cpq --checkpoint output/cpq-s1-step2500.pt --scene O --traffic-density .2 --seed 972000 --episodes 3
```

脚本先用同一批离线数据做 6,000 次行为初始化，再运行 10,000 次 CPQ；上面加载的是**做了 2,500 次 CPQ 更新**的权重。保留原 reward/cost 目标、OOD 对偶惩罚和 Actor 硬筛选，不在驾驶时兜底。因采用行为初始化和小 Actor 学习率，论文需披露训练协议，并将零步初始化作为对照；不能把 warm-start 的结果描述为默认随机初始化 CPQ。原默认命令仍在 README，随机初始化仅调惩罚系数的对照是脚本的 alpha-only。

## 怎样比较、验收

训练种子为 1 和 2；开发环岛 O:970000–970007 用于选检查点。初筛测试为 O:972000–972019、X:973000–973009；需要复查 LSPC 时另取 O:974500–974505、X:974600–974605 作开发，最后一组配对确认用 **O:976000–976019、X:977000–977009**。交通密度 0.2，每回合至多 1,000 步；每方法为 **30 个路况 × 两份独立训练权重 = 60 次驾驶**，不是 60 张独立地图。若已看过这些结果，正式论文比较请另留新种子。

把每个方法、各训练种子、两个场景的输出分开保存。以下命令中的通配符只应匹配同一轮独立测试。

```bash
python -m baseline672.drive_summary --expect-cases 30 output/my-caps-blind-*.jsonl
python -m baseline672.drive_summary --verify-starts --expect-cases 30 output/my-*-blind-*.jsonl
python -m pytest -q tests
```

第一条报告到达、碰撞、离路、超时及平均回报/事故代价；第二条要求每份权重的路况集合与初始观测哈希均一致，否则报错。原始驾驶日志保留每份权重的哈希。能完成任务不代表算法已经最优或有实际道路安全保证。
