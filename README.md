# A5：CNN-VAE 阶段 1

当前仅完成基础 CNN-VAE 的正确性与小规模可行性验证，等待阶段验收。未实现 CVAE、GAN、FID/KID，也未启动正式训练。

## 结构

- `src/data/cifar10.py`：官方训练集固定种子分层划分，独立测试集入口。
- `src/models/vae.py`：四层卷积与四层转置卷积 VAE，潜在维度 128。
- `src/losses/vae_loss.py`：单位方差高斯重构项与 KL，逐图求和后 batch 平均。
- `src/training/trainer.py`：训练采样、验证 posterior mean，分别记录三项 loss。
- `src/utils/seed.py`：Python / NumPy / PyTorch / DataLoader 种子控制。
- `configs/vae_smoke.json`、`scripts/train_vae.py`：受控 smoke 入口；限制最多 3 epoch、2048 train、1024 validation。
- `tests/`：真实数据完整性、模型尺寸、损失、梯度、参数更新和生成测试。
- `experiments/stage1/`：阶段记录、环境检查、测试日志（含首次失败）。
- `outputs/stage1-smoke/`：实际配置、环境、split 哈希、模型摘要、训练日志、CSV、生成网格；checkpoint 本地保留且 Git 忽略。

## 环境与数据

依赖只使用 `requirements.txt` 一套清单。实测环境 Python 3.12.16、torch 2.15.0+cpu、torchvision 0.29.2+cpu。支持新建任务内环境后安装：

```powershell
python -m venv .venv
.venv/Scripts/python.exe -m pip install -r requirements.txt
```

安装时按目标硬件选择匹配的 PyTorch wheel；CPU/CUDA 本地版本后缀不在通用依赖文件固定。此轮未下载或安装依赖，只读复用 `../A4-pca-autoencoder/.venv/Scripts/python.exe` 和 `../A4-pca-autoencoder/data/cifar10`。没有复制数据，也没有改动 A4 的源码、依赖或数据。

独立机器可将 torchvision CIFAR-10 官方缓存放在自己的数据目录；需要首次下载时向 smoke 命令添加 `--download`。加载默认不下载，缺少真实数据时会报错，不回退到伪造数据。所有数据缓存必须在 Git 忽略目录或仓库外。

## 实际复现命令

在本任务目录执行：

```powershell
$a5Python = '../A4-pca-autoencoder/.venv/Scripts/python.exe'
& $a5Python -m pytest -c pytest.ini -v -s tests --data-root ../A4-pca-autoencoder/data/cifar10 --basetemp .test-tmp-stage1
& $a5Python scripts/train_vae.py --config configs/vae_smoke.json --data-root ../A4-pca-autoencoder/data/cifar10 --output outputs/stage1-smoke
```

已有 smoke 目录时入口会拒绝覆盖。复跑请指定新的 `--output`；默认仅保留首轮 stage1-smoke 的小型证据到 Git，其余运行目录默认忽略。测试 `--basetemp` 请选本任务内专用临时目录（pytest 复跑会清理该目录）。

独立克隆后，无需相邻 A4 项目。安装上述依赖后，使用自己的数据缓存；以下下载并复跑的命令仅供复现，本次 Git 整理未执行训练：

```powershell
$a5Python = '.venv/Scripts/python.exe'
& $a5Python scripts/train_vae.py --config configs/vae_smoke.json --data-root data/cifar10 --download --output outputs/stage1-smoke-reproduce
& $a5Python -m pytest -c pytest.ini -v -s tests --data-root data/cifar10 --basetemp .test-tmp-reproduce
```

`experiments/stage1/` 的原始测试日志及 `outputs/stage1-smoke/` 的运行配置、环境记录含当时机器的绝对解释器、数据或临时目录路径。这些路径仅用于溯源，不是迁移后的运行前提；复现时使用自己的 `--data-root` 和解释器。原始日志（包括首次失败）及指标保持原样。

## 版本控制范围

源码（含 `src/data/`）、依赖、配置、测试、项目文档、阶段记录、测试/训练日志、指标 CSV、划分摘要及生成网格纳入 Git。仓库顶层 `data/`、虚拟环境、缓存、测试临时目录、checkpoint 和权重文件排除；其他运行的 `outputs/` 子目录默认排除。本地 smoke checkpoint 保留在磁盘，不随仓库分发。`.env` 等本地凭据配置也不提交。

训练忽略类别标签；验证 `model.eval()` 且使用 `z=mu`。先验生成要求 `model.eval()`。使用 ReLU，不使用 BatchNorm，避免小 batch 的统计差异。loss 是逐图像像素/潜变量求和后取 batch 平均，三项使用同一口径。固定种子 42、Adam 1e-3、beta=1；未使用 warm-up 或调参。

真实测试和指标见 [阶段记录](experiments/stage1/STAGE1_REPORT.md)。正式训练入口与最佳 checkpoint、重构图及曲线等正式产物将在阶段 2 验收后补齐；不要放宽当前 smoke 限制来启动正式训练。
