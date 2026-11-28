# A5 实施计划（PLAN）

> 项目：A5 — CIFAR-10 生成模型  
> 方案版本：v1.0  
> 依据：`REQUIREMENTS.md` 与根目录公共工作规范  
> 当前阶段：阶段 2 CNN-VAE 正式实验已完成：100 epoch、35200次更新、CPU耗时36分40秒，最佳验证轮次96。结果见 `experiments/stage2/STAGE2_SUMMARY.md`，等待阶段审查，不提前实现CVAE。阶段 1 证据保持不变。

## 1. 总体实施策略

按“先验证正确性，再完成基础模型，再扩展条件模型，最后整理研究设计和报告”的顺序推进。

不一次性让 Codex 完成全部训练和报告。每个阶段交付真实证据，经用户和 ChatGPT 验收后再进入下一阶段。

## 2. 任务分解与阶段验收

### 阶段 0：需求和方案冻结（已完成）

**负责人：用户 + ChatGPT**

- 确定 VAE 路线；
- 确定 CNN-VAE 与 Conditional VAE；
- 确定 RobustGen-C 为方案设计，不做代码实现；
- 明确数据划分、初始网络、损失、评价产物和阶段流程。

**验收：** `AGENTS.md`、`REQUIREMENTS.md`、`PLAN.md` 已形成，Codex 启动任务边界清晰。

### 阶段 1：工程初始化与 CNN-VAE 可行性验证

**负责人：Codex；ChatGPT 审查**

工作范围：

1. 检查当前任务仓库、Python/PyTorch/torchvision、CUDA/GPU 和可用磁盘空间；
2. 建立最小工程结构和依赖文件；
3. 实现 CIFAR-10 加载、固定种子分层划分和 `[0,1]` 预处理；
4. 实现 CNN-VAE；
5. 实现重参数化、重构损失、KL 损失和训练/验证循环；
6. 编写数据、模型形状、损失有限性、梯度和生成输出测试；
7. 运行少量 batch 的 smoke test，以及短 epoch 小规模训练。

本阶段不做 100 epoch 正式训练，不实现 CVAE，不开展 FID/KID，不撰写完整报告。

**验收条件：**

- 数据 batch 的形状为 `[B,3,32,32]`，像素范围符合 `[0,1]`；
- Encoder 输出 `mu`、`logvar` 的形状为 `[B,128]`；
- Decoder 输出形状为 `[B,3,32,32]`，像素范围符合 `[0,1]`；
- Total/Reconstruction/KL Loss 均为有限值；
- 反向传播后相关参数具有有限梯度；
- 至少完成一次短时训练更新，保存可核查日志；
- 能从标准正态先验采样并输出图像文件；
- 测试通过情况、运行命令、环境信息和已知问题均有记录。

阶段结束后停止，提交阶段报告等待验收。

### 阶段 2：CNN-VAE 正式实验

**负责人：Codex；资源预算由用户确认**

- 根据阶段 1 结果修正必要问题；
- 确定正式训练配置和运行预算；
- 使用训练集训练，验证集监控和选择 checkpoint；
- 记录每 epoch 的总损失、重构损失和 KL 损失；
- 保存最佳验证 checkpoint 和最终 checkpoint；
- 输出重构对照、随机生成网格、训练曲线；
- 当前轮次在模型与方案锁定前不使用官方测试集进行评价、选择或调参；最终测试评价延后。

本轮已确认：45000/5000、batch128、latent128、hidden512、Adam lr=1e-3、beta=1、seed42。保持模型和损失不变。验证负 ELBO 使用 seed43 的单次后验采样（每轮重置相同噪声）；posterior mean 重构误差单独记录，不用于 checkpoint 选择。以验证采样负 ELBO 选最佳 checkpoint，并保留最终 checkpoint。记录逐维 KL、后验均值方差、平均后验方差，`Var_validation(mu_j)>0.01` 作为描述性活跃维度阈值，不作为硬性坍塌判据。首个完整 epoch 实测后自主判断预算可行性；不得自行改模型或大规模调参。

**验收条件：** 配置、日志、权重、曲线、重构图和生成图齐全；结果可以从命令和配置复现。

### 阶段 3：Conditional VAE 实现与验证

**负责人：Codex；ChatGPT 审查**

- 在现有代码基础上复用卷积主体；
- 增加类别 Embedding；
- Encoder 融合图像特征和类别条件；
- Decoder 融合潜在变量和类别条件；
- 增加类别条件输入、指定类别采样和可视化；
- 完成形状、梯度、类别输入和短时训练测试。

**验收条件：** 给定类别标签和随机潜在变量可以生成对应尺寸的图像；训练与采样接口可运行；没有破坏 VAE 基线。

### 阶段 4：CVAE 正式实验与对照分析

- 尽量使用与 VAE 一致的数据划分、预处理、潜在维度、训练预算和优化器；
- 记录 Total/Reconstruction/KL Loss；
- 输出 10 类条件生成网格；
- 与 VAE 的无条件随机生成结果并列展示；
- 汇总参数量、训练设置和可用评价指标；
- 解释类别可控性、类内多样性和图像质量之间的关系。

**验收条件：** 对照关系公平、所有结果可追溯、报告分析不超出证据。

### 阶段 5：RobustGen-C 研究设计

**负责人：ChatGPT + 用户；Codex 可协助整理文档，但不实现代码**

- 明确目标问题与应用场景；
- 简要参考 Conditional VAE、图像退化和数据增强已有方法；
- 形成两阶段方案：`x_gen = G(z,y)`，`x_out = T_(c,s)(x_gen)`；
- 定义类别、退化类型、严重程度和生成结果；
- 分析可行性、应用价值、创新边界与局限；
- 给出合理的未来验证方案，但不虚构验证结果。

**验收条件：** 问题定义清晰、方法可解释、创新表述克制、工作量与附加题要求相称。

### 阶段 6：报告撰写与最终交付

- 实验结果确定后再撰写结果章节；
- Codex 阅读根目录 `report-template/WRITING_GUIDE.md`；
- 完成 LaTeX 源码、图表、参考文献和 PDF；
- 检查报告与代码配置、日志、图片是否一致；
- 整理源码、配置、测试、README 和必要复现材料；
- 核对课程平台的最终提交要求。

## 3. 第一轮工程结构建议

在不引入过度抽象的前提下，建议：

```text
A5-CVAE-CIFAR10/
├── AGENTS.md
├── REQUIREMENTS.md
├── PLAN.md
├── CODEX_PROMPT.md
├── README.md
├── pyproject.toml              # 或 requirements.txt，择一
├── configs/
│   ├── vae.yaml
│   └── cvae.yaml               # 阶段 3 再启用
├── src/
│   ├── data/
│   │   └── cifar10.py
│   ├── models/
│   │   ├── vae.py
│   │   └── cvae.py             # 阶段 3 再实现
│   ├── training/
│   │   └── trainer.py
│   ├── losses/
│   │   └── vae_loss.py
│   ├── evaluation/
│   │   └── evaluate.py
│   └── utils/
│       ├── seed.py
│       └── visualization.py
├── scripts/
│   ├── train_vae.py
│   └── sample.py
├── tests/
├── experiments/
└── outputs/                    # 日志、图像、checkpoint；按需忽略大文件
```

Codex 可以在不损害清晰度的前提下调整目录。不要为了完全匹配目录树而制造无实际用途的空模块。

## 4. 实验运行与记录规范

每次实验建立独立运行目录，至少包括：

```text
outputs/<experiment_name>/
├── config.yaml
├── environment.txt
├── train.log
├── metrics.csv
├── checkpoints/
├── figures/
└── samples/
```

建议记录字段：

- epoch、global step；
- train total/reconstruction/KL loss；
- validation total/reconstruction/KL loss；
- learning rate；
- epoch duration；
- 随机种子与配置标识。

固定随机种子，并尽可能控制 Python、NumPy、PyTorch 和 DataLoader 的随机性。记录 CUDA/cuDNN 环境；不承诺不同硬件之间完全逐位一致。

## 5. 资源与运行预算控制

- 阶段 1 只允许短时 smoke test，不运行完整训练。
- 正式训练前，Codex 报告预计 epoch 数、单 epoch 耗时、总运行时间和 checkpoint 体积。
- 用户确认资源安排后再启动正式训练。
- VAE 与 CVAE 的正式训练预算应尽量一致。
- 不因追求更漂亮的样本而无上限增加 epoch 或反复训练。
- 如果生成质量不理想，先分析损失、采样和训练现象，再提出有依据的调整建议。

## 6. 对照实验与结果解释

核心对照只有 VAE 与 CVAE，不做庞大的消融矩阵。

必须分析：

1. 普通 VAE 是否能从先验采样生成合理图像；
2. 重构图像与随机生成图像的差异；
3. KL 与重构项的训练变化；
4. CVAE 指定类别生成是否体现条件控制；
5. 同一类别不同潜在向量带来的变化；
6. 条件控制是否伴随类内多样性或视觉质量方面的权衡。

FID/KID、独立分类器评价可在核心实验完成后再判断是否值得加入。

## 7. 风险与应对

| 风险 | 处理 |
|---|---|
| VAE 生成图像模糊 | 如实分析；先检查重构、KL 和潜在采样，不盲目堆复杂模块 |
| KL 项过强或过弱 | 检查归约口径和训练曲线，必要时提出一致的 warm-up 方案 |
| CVAE 条件不明显 | 检查标签映射、条件融合和采样接口 |
| 训练资源不足 | 先基准测试，再调整 epoch/批量大小并记录 |
| 指标依赖或实现不可靠 | 不强行报告 FID/KID，以真实图像和训练证据完成基础分析 |
| 数据泄漏 | 测试集仅最终评估，固定 train/val/test 边界 |

## 8. 当前阶段交付要求

阶段 1 已完成并通过审查。阶段 2 交付真实运行配置、环境、日志、CSV、训练曲线、最佳/最终 checkpoint（仅本地）、固定种子生成网格、验证集重构对照、潜在空间统计、回归测试证据和简洁阶段总结。源码、配置、小型证据按逻辑提交并推送至已配置的 GitHub；权重不提交。以下为已完成的阶段 1 交付清单：

1. 工程结构与依赖说明；
2. 环境检测结果；
3. 数据加载与划分测试结果；
4. CNN-VAE 模型结构摘要和张量形状；
5. 单元测试结果；
6. smoke test 命令、日志、耗时和生成样本；
7. 已知问题及下一阶段建议。

阶段 2 结束后等待验收，不提前实现 CVAE。
