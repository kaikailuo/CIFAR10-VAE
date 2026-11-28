# A5：CIFAR-10 CNN-VAE

阶段 1 已通过审查（`810eac3`）；阶段 2 使用相同模型和损失完成100 epoch CNN-VAE正式实验，CPU耗时36分40秒。未实现 CVAE、GAN 或 FID/KID。阶段 1 原始证据保留。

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

阶段 1 真实测试和指标见 [阶段记录](experiments/stage1/STAGE1_REPORT.md)。阶段 1 的 `scripts/train_vae.py` 仍保留原 smoke 限制。

## 阶段 2 正式实验

实际结果见 [阶段 2 总结](experiments/stage2/STAGE2_SUMMARY.md)：最佳为epoch96，验证采样负ELBO **45.8312**、KL **11.8791**，活跃维度 **16/128**。最终epoch100验证负ELBO **46.0253**。重构与生成保留粗略颜色/布局，仍明显模糊；未见全面后验坍塌证据，潜在利用集中。没有官方测试集模型评价或FID/KID结果。

正式入口 `scripts/train_vae_formal.py` 使用 `configs/vae_formal.json`：45000/5000、100 epoch、batch128、latent128、hidden512、Adam lr=1e-3、beta=1、seed42，CPU4线程，2小时训练预算。正式入口不加载官方测试集，不接受自动下载。使用已有数据缓存，例如：

```powershell
$a5Python = '.venv/Scripts/python.exe'
& $a5Python scripts/train_vae_formal.py --config configs/vae_formal.json --data-root data/cifar10 --output outputs/my-formal-run
```

该入口也支持独立 smoke 验证，使用 `--smoke --config configs/vae_smoke.json` 与新的输出目录；不会覆盖原运行。可用 `--formal-smoke-output <目录>` 启用 checkpoint/图像/指标重载集成回归测试。

验证每轮固定 seed43 后验采样一次估计负 ELBO，`validation_total` 用于选择 best；posterior mean 重构误差单独记录为 `validation_mean_reconstruction`，不用于模型选择。均省略高斯固定常数。不要将阶段 1 的 posterior mean 验证总损失与阶段 2 的采样负 ELBO直接比较。

正式证据在 `outputs/stage2-vae-seed42/`，回归 smoke 在 `outputs/stage2-regression-smoke/`。保存配置、环境和源码哈希、split哈希、训练日志/CSV、best/final 验证及逐维潜在统计、训练曲线、固定种子先验图与重构对照。重构网格每8列的三行依次为原图、均值重构、采样重构。活跃维度定义为验证集 Var(mu)>0.01，仅作诊断。权重 `checkpoints/best.pt` 与 `final.pt` 保留本地并忽略；其他自定义运行目录默认忽略。运行方法、预算与指标定义见 [阶段 2 执行记录](experiments/stage2/PROTOCOL.md)。

训练结束后，在任务目录运行离线整理（需本地 checkpoint 及原运行源码）：

```powershell
& $a5Python scripts/analyze_vae_run.py --output outputs/stage2-vae-seed42
```

该命令不读取数据集，核验指标、哈希、逐维CSV和图像，保存 `artifact_verification.json` 以及最佳/最终模型的逐维潜在诊断图 `figures/latent_statistics.png`。
