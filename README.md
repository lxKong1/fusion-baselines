# FUSION Baselines · MetaDrive 离线驾驶

用同一份 **671 条离线轨迹**从头训练 FUSION、Safe BC、CPQ、CAPS-IQL、GDCBF、LSPC-O 或 BCRL，再把**自己训练出的策略**放入 MetaDrive 实际驾驶。代码与[训练数据](https://github.com/lxKong1/fusion-baselines/releases/tag/offline671-v1)在同一个仓库。

## 1. 获取代码和配置环境

以下命令在 Linux 上执行。需要 Git、Conda 和约 6 GiB 的数据空间（环境另计）。短训练和无窗口驾驶都支持 CPU。

```bash
git clone https://github.com/lxKong1/fusion-baselines.git
cd fusion-baselines
conda env create -f environment.yml
conda activate fusion-baselines-v1
bash scripts/install_metadrive.sh
python -m pip check
```

所有命令都在仓库根目录运行。如果环境已建好，直接激活即可。我们使用 Python 3.8.20、PyTorch 1.10.1、Gym 0.21 和 [FUSION 作者的 MetaDrive fork](https://github.com/HenryLHH/metadrive_clean)；安装脚本固定了提交并修正其 Gym 依赖声明，请勿替换为 PyPI 最新版。环境文件面向 Linux x86-64。

**已克隆 `main`**：先保留自己的改动，在干净的 `main` 上运行 `git pull --ff-only origin main`，激活原环境。无需重装 MetaDrive。只有训练 BCRL 需要按第 3 步单独安装 JAX 环境。

## 2. 准备数据（二选一）

当前使用 **offline671-v1**：仅移除了旧包中唯一超时的 FUSION 环岛轨迹（O，seed `180031`，1,000 步），不删除碰撞和离路样本。Python 包名仍为 `baseline672`。新旧版本的训练结果请分开记录，闭环评估仍统计超时。

**已有解包后的 `dataset/offline672-v1/`**：更新代码后在本地转换一次，不用重新下载。原目录不动，新目录需要约 4.8 GiB 空间。

```bash
python -m baseline672.data upgrade
python -m baseline672.data verify
```

**首次下载**：

```bash
curl -fL --retry 3 -O https://github.com/lxKong1/fusion-baselines/releases/download/offline671-v1/offline671-v1.zip
python -m baseline672.data unpack --archive offline671-v1.zip
python -m baseline672.data verify
```

也可以浏览器进入上面的发布页下载 **offline671-v1.zip**（不是 Source code）。下载约 144 MiB，解包到 `dataset/offline671-v1/`，约 4.8 GiB。解包时校验文件，不覆盖已存在的目录。ZIP SHA256：`7671dbfb3c49b520f67ff75f1233956ef9f84dfae2e571e9469637d4622d6fc6`。

| 策略 | 使用的数据 | 观察输入 |
|---|---|---|
| FUSION | 全部 671 条 | 20 步历史，含 state35、LiDAR、BEV、动作及回报/代价条件 |
| Safe BC | 筛出的 556 条成功且全程零 cost 的轨迹（124,293 个动作） | 当前 state35 |
| CPQ | 全部 671 条，含 115 个正 cost 转移 | 当前 state35 |
| CAPS-IQL | 全部 671 条；用原始事故 cost 训练负代价价值，部署时按剩余预算选策略头 | 当前 state35 |
| GDCBF | 全部 671 条；仅在训练内部将原始 cost 换算成屏障标签，部署时给扩散候选动作打分 | 当前 state35 |
| LSPC-O | 全部 671 条；用代价优势学习安全动作解码器，用奖励优势学习潜在动作选择器 | 当前 state35 |
| BCRL | 全部 671 条；学习任务策略和安全策略，驾驶时根据剩余预算和状态代价估计切换 | 当前 state35 |

数据来自 472 条人工驾驶、199 条 FUSION 驾驶，保留 140,345 个有效转移；556 次成功、77 次碰撞、38 次离路、0 次超时。没有预先拆分训练/验证/测试集。每条 T 步轨迹包含 T+1 帧观测（35 维状态、240 维 LiDAR、5×84×84 的语义鸟瞰图），以及 T 个二维动作、奖励、碰撞或离路代价、终止标记和超时标记。`manifest.json` 记录轨迹来源、场景、种子、结局及校验信息。

## 3. 训练baseline，测试效果

七种算法任选一组。用第 2 步准备的 offline671-v1 从头训练，再在 MetaDrive 环岛测试自己的模型：`--checkpoint` 填本次训练生成的权重路径。不需要下载预训练模型。重跑时请换一个输出路径，训练和驾驶命令里的路径一起改。文件名含 `-smoke` 的是 CPU 短训示例，只用于验证流程。

**FUSION**

从全部 671 条轨迹中等概率抽取，不筛选或额外加权安全关键事件。旧版权重仍能加载，但包含关键事件重采样的训练结果不能当作这版基线；请换新输出路径从头训练。

```bash
python -m baseline672.fusion_policy --data dataset/offline671-v1 --output output/fusion-smoke.pt --steps 2 --batch-size 4 --seed 1 --device cpu
python -m baseline672.drive --algo fusion --checkpoint output/fusion-smoke.pt --scene O --traffic-density 0.2 --seed 940000
```

**Safe BC**

```bash
python -m baseline672.safe_bc --data dataset/offline671-v1 --output output/safe-bc-smoke.pt --steps 16 --seed 1 --device cpu
python -m baseline672.drive --algo safe-bc --checkpoint output/safe-bc-smoke.pt --scene O --traffic-density 0.2 --seed 940000
```

**CPQ**

```bash
python -m baseline672.cpq_policy --data dataset/offline671-v1 --output output/cpq-smoke.pt --steps 8 --batch-size 128 --seed 1 --device cpu
python -m baseline672.drive --algo cpq --checkpoint output/cpq-smoke.pt --scene O --traffic-density 0.2 --seed 940000
```

这三个短训示例若要延长，可替换 `--steps`、`--batch-size` 并更换输出路径：FUSION 为 4,000 次更新 / batch 128，Safe BC 为 50,000 / 128，CPQ 为 100,000 / 512。它们是示例，不是统一或调优过的比较预算。

CPQ 也提供行为初始化的训练方式，初始化同样只用这 671 条离线轨迹，不加载外部模型：

```bash
bash scripts/train_cpq_minimal.sh warm-tuned 1 output/cpq-s1.pt cuda:0
python -m baseline672.drive --algo cpq --checkpoint output/cpq-s1.pt --scene O --traffic-density 0.2 --seed 940000
```

下面三组都用全部 671 条轨迹。训练脚本的参数依次是算法名、训练种子、输出路径和设备；没有 GPU 时，把 `cuda:0` 换成 `cpu` 即可。

**CAPS-IQL**

```bash
bash scripts/train_three_baselines.sh caps-iql 1 output/caps-s1.pt cuda:0
python -m baseline672.drive --algo caps-iql --checkpoint output/caps-s1.pt --scene O --traffic-density 0.2 --seed 940000 --episodes 3
```

**GDCBF（smooth 版本）**

```bash
bash scripts/train_three_baselines.sh gdcbf 1 output/gdc-s1.pt cuda:0
python -m baseline672.drive --algo gdcbf --checkpoint output/gdc-s1.pt --scene O --traffic-density 0.2 --seed 940000 --episodes 3
```

**LSPC-O**

```bash
bash scripts/train_three_baselines.sh lspc 1 output/lspc-s1.pt cuda:0
python -m baseline672.drive --algo lspc --checkpoint output/lspc-s1.pt --scene O --traffic-density 0.2 --seed 940000 --episodes 3
```

**BCRL**

首次训练先运行一次安装脚本。它下载固定版本的作者代码，在 `output/bcrl-env` 单独安装 Python 3.11 和 CPU 版 JAX（找不到 `python3.11` 时用 Conda 创建）。保持第 1 步的 MetaDrive 环境激活即可。

```bash
bash scripts/install_bcrl.sh
```

训练时 `--output` 指定新目录，步数须为 10 的倍数。驾驶时用原环境的 `python`，加载该目录下的 `bcrl-<步数>.npz`。

```bash
output/bcrl-env/bin/python -m baseline672.bcrl_train --steps 10000 --seed 0 --normalize --max-cost-to-learn 0.1 --output output/bcrl-s0
python -m baseline672.drive --algo bcrl --checkpoint output/bcrl-s0/bcrl-10000.npz --cost-limit 0.2 --scene O --traffic-density 0.2 --seed 940000 --episodes 3
```

默认无窗口；在有图形桌面的机器上，给驾驶命令加 `--render` 即可观看。`--episodes` 控制回合数，`--traffic-density` 控制车流密度，`--scene` 可选 S/O/R/T/X。车辆执行自己的策略，没有外部接管。正式比较请使用相同场景、密度和独立评估种子；加 `--fresh-env` 可逐回合重建环境并记录起点指纹。

要保存测试结果，在驾驶命令后加 `--results output/drive.jsonl`；结束后运行 `python -m baseline672.drive_summary output/drive.jsonl` 汇总到达、碰撞、离路、超时、平均奖励和平均事故代价。每次测试使用新文件名。判断事故看 `outcome` 和 `cost`（首次碰撞或离路为 1），不要把模拟器的稠密代价 `env_cost` 或算法自己的筛选率当成事故率。只加载可信的 PyTorch 权重。

## 4. 适配和扩展

- [FUSION](baseline672/fusion_policy.py) 沿用[作者的轨迹内随机截窗方式](https://github.com/HenryLHH/fusion/blob/dd9e5e4b8211070bbe01b478a028e567216eb90f/fusion/agent/fusion/utils.py#L150)。轨迹间使用等概率有放回抽样，区别于作者按顺序遍历。每个窗口最多 20 步，动作损失只对有效位置计算均方误差；保留状态、回报、代价预测和双模拟辅助训练。新权重记录 `sampling=uniform_trajectory_random_window`。部署初始目标为 RTG=200、CTG=0。
- [Safe BC](baseline672/safe_bc.py) 按轨迹真实结局和 cost 筛选，用原 StateEncoder 的 35→64→64→4 状态分支模仿动作，推理取有界均值。
- [CPQ](baseline672/cpq_core.py) 在合法动作上更新在线代价 Critic 的分布外惩罚。第 3 步的 `warm-tuned` 配置先拟合离线记录动作，再按 CPQ 的奖励、代价目标和 Actor 筛选规则训练；与默认随机初始化配置区分记录。
- [CAPS-IQL](baseline672/caps_iql.py) 沿用[作者的多策略头选取规则](https://github.com/yassineCh/CAPS/blob/f578c22d1ef43e5cfd400779bac9becb98b33733/osrl/algorthims/capsiql.py)。`--cost-limit` 是整回合事故代价预算；若没有动作符合预算，选估计代价最低的动作。
- [GDCBF](baseline672/gdcbf.py) 参照[作者的 MetaDrive smooth 版本](https://github.com/AyanRoy24/GDCBF/tree/ead3712adcbc9123781b07e006704178d58753d9/Metadrive)。双屏障从扩散动作中筛选；−1/+25 仅是训练标签。与作者实现不同，本版在事故或成功末步直接用该步标签作为屏障目标；仅超时仍用后继估值。
- [LSPC-O](baseline672/lspc.py) 参照[作者实现](https://github.com/PrajwalKoirala/LSPC-Safe-Offline-RL/tree/6bad52294101b1b27ad48e42f1966cbf7ea5c8f6)，用代价学习动作解码器，用奖励训练潜在动作选择器，驾驶时二者一起使用。脚本的安全门槛用于训练，不是接管阈值。
- [BCRL](baseline672/bcrl_train.py) 直接调用[作者确定性版本](https://github.com/janakact/bcrl/blob/c4de5223bf6c2b237c47419bb736163019fc9f12/bcrl_det.py)的训练更新，补丁只移除 DSRL 环境注册导入。`--normalize` 和 `--max-cost-to-learn` 分别启用原版奖励与代价归一化、设置训练预算采样上限，避免 0/1 事故预算在推理时全部落到同一个下限。[驾驶时](baseline672/bcrl.py)的 `--cost-limit` 是回合预算，与车流密度无关；`safe_steps` 是安全策略的执行步数，`switches` 是两支策略之间的切换次数。
- 添加下一个方法时，复用 [load_episodes](baseline672/data.py)，为自己的 checkpoint 实现 `reset()`、`act(obs)`、`observe(action,reward,cost)`，在[驾驶入口](baseline672/drive.py)的 `MODULES` 注册；如果新策略使用 BEV，还需启用相应环境观测。附训练和驾驶两条命令即可。
- 单元测试：`python -m pytest -q tests`（不需要下载完整数据）。

策略实现改编自 [FUSION](https://github.com/HenryLHH/fusion)，保留上游[软件许可证](LICENSE)及代码署名；MetaDrive 通过其上游单独安装。软件许可证不为另行发布的轨迹数据授予额外许可。
