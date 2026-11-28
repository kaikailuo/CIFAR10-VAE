# A5 阶段 2 执行记录与口径

用户在阶段 1 基线 `810eac3` 上批准 CNN-VAE 正式实验。只读复用 A4 的 Python 与 CIFAR-10 缓存，无依赖安装或数据复制，不修改其他任务。

## 固定方案

- 官方训练集按 seed42 分层划分 45000/5000，预处理仍为 ToTensor；正式入口不导入或加载官方测试集。
- 100 epoch、batch128（末 batch 保留）、latent128、hidden512、Adam lr=0.001、beta=1、seed42、CPU 4 threads、workers0。
- 已审查的 `src/models/vae.py` 和 `src/losses/vae_loss.py` 保持不变；阶段 1 原始证据不改。
- loss 为逐图求和后样本平均；单位方差高斯重构 `0.5*SSE` 加解析 KL，省略固定常数。不是像素平均 MSE，也不是精确负对数似然。
- 训练使用随机后验采样；验证使用局部 generator seed43，每个图像每轮单次采样，固定顺序和 batch。验证随机数与训练 RNG 隔离。
- `validation_total` 是固定噪声 Monte Carlo 负 ELBO 估计，用于最佳 checkpoint 选择。`validation_mean_reconstruction` 是 z=mu 的 `0.5*SSE`，仅为重构诊断，不称为 ELBO。
- 潜在统计使用全部验证集：逐维 mean(mu)、population Var(mu)、mean(exp(logvar))、mean KL、聚合后验方差 Var(mu)+mean(exp(logvar))。活跃单元阈值 Var(mu)>0.01；另计 mean KL>0.01 的维度数，均为描述性阈值。
- 固定先验生成 seed44；重构对照选验证集固定顺序前32张，采样重构 seed45。每8列依次为原图、后验均值重构、后验采样重构三行；共4组。每10 epoch 及第1轮保存过程图，最终分别加载 best/final 生成图和完整潜在统计。
- 保存 optimizer、epoch、指标、配置及 Python/NumPy/Torch/DataLoader RNG 状态；没有提供自动续训入口。`final.pt` 随完整 epoch 更新，`best.pt` 仅验证采样负 ELBO 改善时更新。记录源文件哈希及运行前 Git SHA/状态。

## 预算

训练预算7200秒。以首个完整 epoch 的训练+双口径验证耗时投影100轮（不作为实际结果）。后续按最近5轮最大耗时预留下一轮与保存开销，预算不足则停止；每个训练/验证 batch 检查截止时间，预留30秒收尾。发生中断时另存 interrupted.pt，不将部分 epoch 冒充完整 final；结束后重载 best/final 验证、出图。阶段 1 粗略估计为每轮31–34秒，本轮新增验证解码，实际以 feasibility.json 与日志为准。两个含Adam checkpoint预计合计约50 MiB，仅保留本地。

## 命令

在 A5 项目目录执行，解释器变量为本地已有环境：

```powershell
$a5Python = '../A4-pca-autoencoder/.venv/Scripts/python.exe'
& $a5Python -m pytest -c pytest.ini -v -s tests --data-root ../A4-pca-autoencoder/data/cifar10 --basetemp .test-tmp-stage2-unit
& $a5Python scripts/train_vae_formal.py --smoke --config configs/vae_smoke.json --data-root ../A4-pca-autoencoder/data/cifar10 --output outputs/stage2-regression-smoke
& $a5Python -m pytest -c pytest.ini -v -s tests --data-root ../A4-pca-autoencoder/data/cifar10 --formal-smoke-output outputs/stage2-regression-smoke --basetemp .test-tmp-stage2-regression
& $a5Python scripts/train_vae_formal.py --config configs/vae_formal.json --data-root ../A4-pca-autoencoder/data/cifar10 --output outputs/stage2-vae-seed42
& $a5Python scripts/analyze_vae_run.py --output outputs/stage2-vae-seed42
```

新机器安装 requirements.txt 后改用自己的解释器与数据缓存；两类输出目录已有时均拒绝覆盖，复跑需使用新目录。阶段 1 smoke 入口及配置仍独立保留。原测试中的官方测试集访问仅限原有数量/标签/完整性回归检查，不输入模型、不选择或调参。

## 准备验证

- 首次单元回归11 passed / 1 skipped（尚无 formal smoke 产物）；随后实际完成2 epoch真实数据 smoke（1024/256），测试 best/final、指标重载一致性与图像输出后，完整12项测试全部通过，见 tests.log。
- 模型结构和损失源码无修改。正式实验已完成100 epoch，实际结果、局限和下一步见 [STAGE2_SUMMARY.md](STAGE2_SUMMARY.md)，负结果同样保留。
- `scripts/analyze_vae_run.py` 为离线整理入口：不访问数据集，核验 epoch/step、指标归约与最优轮次、checkpoint/原运行源码字节哈希、权重有限性、CSV/JSON一致性和PNG完整性，输出 `artifact_verification.json` 与 `figures/latent_statistics.png`。已在真实 smoke 产物上通过，见 smoke_artifact_verification.log；正式结果使用同一入口核验。
