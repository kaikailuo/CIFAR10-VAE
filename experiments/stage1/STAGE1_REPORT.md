# A5 阶段 1 验证记录

日期：2026-11-28（Asia/Shanghai）。仅工程初始化、基础 CNN-VAE 和受控 smoke training。阶段结束后停止，等待用户与 ChatGPT 审查。本文为阶段运行记录，不是课程完整实验报告。

## 1. 环境与仓库

- A5 开始时仅有 `AGENTS.md`、`REQUIREMENTS.md`、`PLAN.md`，无独立 Git 仓库。已初始化 A5 独立仓库；无 reset、clean、远程配置、push 或提交操作。根仓库检查前后均干净。
- 默认 Python 为 3.13.18，未安装 torch/torchvision；实测采用已有 A4 环境 Python **3.12.16**，只读复用依赖和 CIFAR-10 缓存，避免重复下载。
- PyTorch **2.15.0+cpu**；torchvision **0.29.2+cpu**；NumPy **2.5.5**；Pillow **13.0.0**；pytest **9.2.0**。依赖仅由 `requirements.txt` 管理。
- CUDA build / cuDNN 均为 null，`torch.cuda.is_available()` 为 **False**；`nvidia-smi` 不存在。使用 **CPU，4 线程**，未启用 Intel XPU 或其他替代加速。
- 注册表识别 GPU：**Intel(R) Arc(TM) B390 GPU**，驱动 **32.0.101.8359**。无法通过受限 CIM 获得显存；注册表 `MemorySize` 为旧式 32 位字段，不能可靠代表独立或共享显存，故显存标注**未可靠取得**，不作为 CUDA 资源。
- D 盘结束检查可用 **345,191,133,184 bytes（约 321.48 GiB）**。原始显卡/磁盘记录见 `host_environment.txt`；解释器、CUDA、线程及平台见 `../../outputs/stage1-smoke/environment.json`。

## 2. 工程结构

新增 `.gitignore`、`requirements.txt`、`pytest.ini`、`README.md`、`configs/vae_smoke.json`；代码分为 data / models / losses / training / utils；增加 `scripts/train_vae.py` 与 8 项测试。

小型阶段证据保存在 `experiments/stage1/` 与 `outputs/stage1-smoke/`。数据、缓存、虚拟环境和 `.pt/.pth` 权重均忽略；源码、配置、测试、日志、指标和本轮生成网格保留。原有方案内容不改，仅更新状态。

## 3. 模型摘要

总参数量 **2,168,259**。Encoder/hidden/mu/logvar/project/decoder 参数分别为 690144 / 524800 / 65664 / 65664 / 132096 / 689891。

| 部分 | 实际验证的张量形状（B=2） |
|---|---|
| 输入 | `[2,3,32,32]` |
| 四层 Conv2d | `[2,32,16,16]` → `[2,64,8,8]` → `[2,128,4,4]` → `[2,256,2,2]` |
| Flatten / hidden | 1024 → 512，ReLU |
| mu / logvar | 各 `[2,128]` |
| Decoder 投影 | `[2,256,2,2]` |
| 四层 ConvTranspose2d | `[2,128,4,4]` → `[2,64,8,8]` → `[2,32,16,16]` → `[2,3,32,32]` |

所有卷积 kernel=4、stride=2、padding=1；中间层 ReLU，最终 Sigmoid；未加 BatchNorm。训练用 `mu + exp(0.5*logvar)*eps`，验证用 `mu`，先验用独立种子 43 采样 `N(0,I)`。模型没有标签输入。

## 4. 数据验证

使用 torchvision CIFAR10，ToTensor，无随机增强或均值方差标准化。固定 NumPy RNG seed=42，在官方训练集每类取 500 validation、4500 train，分别打乱；完整索引 SHA256 已写入 `data_split.json`。

| 划分 | 总量 | 每类数量（按官方 0–9 顺序） |
|---|---:|---|
| train | 45000 | 各 4500 |
| validation | 5000 | 各 500 |
| official test | 10000 | 各 1000 |

类别顺序为 airplane / automobile / bird / cat / deer / dog / frog / horse / ship / truck。测试验证了 train/val 不重叠、并集恰为 50000 个官方训练索引、同种子一致且换种子改变。测试集仅检查完整性、数量与标签分布，没有输入模型，没有计算测试损失，也没有用于调参。

真实 batch 为 `[128,3,32,32]`、float32，实测范围 **[0,1]**。官方训练缓存像素全局最小/最大值为 0/255。Smoke 使用固定划分中前 1024/256 张（完整划分严格分层，小子集是随机前缀，无强制等量）：

- train 每类 `[90,114,95,99,103,135,97,96,98,97]`；
- validation 每类 `[21,26,28,24,20,26,27,29,24,31]`。

## 5. 测试命令与结果

以下命令均在 A5 目录执行，解释器为已有 A4 环境：

```powershell
& ../A4-pca-autoencoder/.venv/Scripts/python.exe -m pytest -c pytest.ini -v -s tests --data-root ../A4-pca-autoencoder/data/cifar10 --basetemp .test-tmp-stage1
```

最终 **8 passed，0 failed，0 error，3.19 秒**，见 `tests.log`。覆盖真实数据划分/batch、Encoder、Decoder、精确 loss 归约、全部参数有限梯度、先验图像保存、单步参数与 loss 变化、重参数化分布及 train/eval 行为。

精确 loss 测试使用构造张量校验公式：recon=1536、KL=64、beta=0.5 时 total=1568；构造张量仅用于单元测试，不作为实验数据。真实数据用于划分测试及 smoke training。

单步 Adam 更新（随机张量正确性测试）前/后确定性 posterior-mean loss：**129.457626 → 129.344879**，参数确实改变，梯度全为有限值。

首次命令未显式选择 `pytest.ini` 或 basetemp，复用环境自动选到了 A4 的 pytest 配置，结果 **7 passed、1 setup error**：沙箱系统临时目录创建失败。已添加 A5 配置并将临时目录指向 A5，复测通过。首次错误完整保留在 `tests_initial_temp_error.log`，未把它描述为模型失败。

## 6. Smoke training

```powershell
& ../A4-pca-autoencoder/.venv/Scripts/python.exe scripts/train_vae.py --config configs/vae_smoke.json --data-root ../A4-pca-autoencoder/data/cifar10 --output outputs/stage1-smoke
```

配置：seed=42；latent=128；hidden=512；batch=128；Adam lr=1e-3；beta=1；CPU 4 threads；num_workers=0；1024 train / 256 validation；**2 epoch，共 16 optimizer steps**。无测试集访问。

每图 recon=`0.5*sum((x-x_hat)^2)`，KL 对潜在维度求和，总损失 `recon+beta*KL` 后按 batch 平均，epoch 用样本量加权。训练 posterior 随机采样，验证 posterior mean，因此两列不是完全相同的采样口径，不能据此直接比较泛化差距。

| epoch | train total | train recon | train KL | val total | val recon | val KL | epoch 秒 |
|---|---:|---:|---:|---:|---:|---:|---:|
| 1 | 100.552292 | 100.517753 | 0.034539 | 98.226925 | 98.213665 | 0.013265 | 0.849366 |
| 2 | 98.586167 | 98.570319 | 0.015848 | 98.302189 | 98.288025 | 0.014158 | 0.789333 |

训练入口内部总耗时 **2.619047 秒**（含数据加载、采样和保存，不含 Python import）；工具测得进程命令耗时 **7.223861 秒**。原始精度见 `metrics.csv`、`train.log`，命令输出另存 `smoke_console.log`。

- 64 张先验样本：`outputs/stage1-smoke/samples/prior_grid.png`，输出 tensor `[64,3,32,32]`，范围 **[0.2711903,0.5289136]**。已打开核查：网格正常、样本近灰且仅有微弱纹理，不具备语义质量证据。
- 最终 smoke checkpoint：`outputs/stage1-smoke/checkpoints/last.pt`，**26,043,473 bytes（约 24.84 MiB）**，含模型、Adam 状态、配置和 epoch，本地保留且不入 Git。
- 模型、完整配置、环境、划分摘要和计时分别保存在同目录 `model.txt` / `config.json` / `environment.json` / `data_split.json` / `summary.json`。

## 7. 已知问题与边界

- CPU 正确性闭环已通过；未验证 CUDA、Intel XPU 或独立新建环境安装。当前环境/数据路径依赖 A4 的只读缓存；迁移时按 README 使用自己的解释器与缓存。
- Smoke 的 KL 很小、第二轮验证总损失略升，先验生成接近灰色。仅 16 步不能判断 posterior collapse 或正式训练效果；未改 beta、未加入 warm-up，也未追加调参。
- 显存无法可靠取得；没有可用 CUDA。本阶段没有正式训练、最佳验证模型选择、完整曲线/重构对照或测试集最终指标；这些属于后续阶段。
- 不承诺不同硬件、版本之间逐位一致；当前配置启用确定性算法并保存种子和 split 哈希。

## 8. 下一步与预算确认

具备进入基础 VAE 正式训练的**工程正确性条件**，须先由用户与 ChatGPT 验收。仍需确认正式环境、epoch 数和时间/费用上限。

仅据本次 CPU 小子集（10 个 train+val batch 每轮约 0.79–0.85 秒）线性外推，完整 45000/5000、batch128 共 352+40 batch，每轮约 **31–34 秒**，候选 100 epoch 约 **52–56 分钟**。这不是全量实测，受缓存、线程与存储影响可能明显偏离；建议若选本机 CPU，明确批准 100 epoch 与最多 2 小时时间预算，先核查首个完整 epoch 再决定是否继续，禁止本阶段自行启动。

现有带 Adam checkpoint 约 24.84 MiB，两个类似 checkpoint 约 49.7 MiB；仅模型参数 float32 约 8.27 MiB。正式训练前需补最佳/最终 checkpoint、重构对照和曲线等阶段 2 产物。若改用云 GPU，应先确认硬件、费用与预算，不开展付费试跑。
