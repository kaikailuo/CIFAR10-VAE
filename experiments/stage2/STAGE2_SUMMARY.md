# A5 阶段 2：CNN-VAE 正式实验总结

**已完成100 epoch，待阶段审查。** 基线 `810eac3`；正式训练代码版本 `6417cf48ccb73d6afa5176a97cbae89dbb02187a`。模型、损失和阶段1证据未修改，无调参或追加训练。完整命令及评价口径见 [PROTOCOL.md](PROTOCOL.md)。

## 执行与预算

45000/5000固定分层划分，哈希与阶段1一致；100 epoch、batch128、latent128、hidden512、Adam lr=1e-3、beta=1、seed42。只读复用本机A4的Python/CIFAR-10缓存；CPU4线程，无下载、依赖安装、数据复制或付费算力。

首轮训练+双口径验证 **17.7259秒**，当时投影100轮约29.54分钟。实际单轮中位数 **18.9636秒**，范围 **17.7259–32.5641秒**；总耗时 **2200.0124秒（36分40秒）**，含加载、保存、最终重载验证和图表生成，不含独立离线核验。共 **35200次参数更新**，未触发7200秒预算停止。

## 实际指标

全部为每图求和后样本平均，重构项是 `0.5*SSE`，KL为解析值；省略固定高斯常数。验证负ELBO使用seed43的单次固定后验采样，posterior mean重构误差单独记录。

| 指标 | 最佳 epoch96 | 最终 epoch100 |
|---|---:|---:|
| Train total | 45.369095 | 45.349071 |
| Train reconstruction | 33.459500 | 33.433192 |
| Train KL | 11.909595 | 11.915879 |
| Validation sampled negative ELBO | **45.831177** | 46.025260 |
| Validation sampled reconstruction | 33.952072 | 34.001594 |
| Validation KL | 11.879104 | 12.023667 |
| Validation posterior mean reconstruction | 29.438670 | 29.494826 |
| Active units：Var(mu)>0.01 | 16/128 | 16/128 |
| Mean KL per dimension>0.01 | 14/128 | 14/128 |

epoch96由全部100轮验证采样负ELBO最小值选出。均值重构误差最小值实际出现在epoch94（29.149941），未混用这一指标选择checkpoint。后期曲线缓慢改善并有波动，没有非有限损失或梯度异常。

## 关键现象与局限

- **未见全面后验坍塌证据，但维度利用明显集中。** 最佳模型16个活跃单元，13个维度mean KL>0.1，前10维（按KL排序）贡献总KL的 **89.46%**。多数维度的后验方差接近1、均值变化很小；少数维度明显偏离先验。最佳模型平均后验方差0.919563、平均Var(mu)为0.080012、平均聚合后验方差0.999575。总体均值接近先验不能代替逐维检查；阈值仅为描述性诊断。
- 已目视检查训练曲线、潜在统计图、固定种子过程样本及best/final结果。重构保留主要颜色和粗略布局，细节明显丢失；先验样本有色彩和轮廓差异，但仍以模糊色块为主，缺少清晰稳定的类别语义。损失下降不代表生成质量达标。
- 可能与当前单位方差高斯平方误差目标、KL权衡及模型表示能力有关；这是基于现象的解释，未做消融，不能确认单一原因。本轮未修改网络、观测模型、beta、学习率或引入warm-up。
- 单seed、仅CPU验证，单次固定噪声Monte Carlo验证未估计采样不确定性；未计算FID/KID。正式入口未加载官方测试集，也无测试集模型选择、调参或最终性能结果。原回归测试对测试集仅做数量/标签/完整性检查。

## 验证与产物

- 完整回归 **12 passed**，见 [tests.log](tests.log)；正式入口先完成2 epoch真实数据smoke，再执行正式训练。首次11 passed/1 skipped是尚未提供smoke产物时的预检查，日志保留。
- [正式产物校验](artifact_verification.log)通过：100轮/35200步、指标归约、最佳轮次、源码与checkpoint哈希、权重有限性、逐维CSV/JSON一致性及28张PNG完整性均已核对。详见运行目录的 `artifact_verification.json`。
- 正式目录：[outputs/stage2-vae-seed42](../../outputs/stage2-vae-seed42/)。包含config/environment/source哈希、split摘要、model、metrics.csv、train.log、summary、best/final验证与逐维CSV；[训练曲线](../../outputs/stage2-vae-seed42/figures/training_curves.png)、[潜在诊断图](../../outputs/stage2-vae-seed42/figures/latent_statistics.png)、[最佳先验图](../../outputs/stage2-vae-seed42/samples/best/prior_grid.png)、[最佳重构对照](../../outputs/stage2-vae-seed42/samples/best/reconstruction_grid.png)。重构图每8列三行依次为原图、均值重构、采样重构；固定先验seed44，采样重构seed45。第1/10/20…100轮及best/final网格全部保留。
- 本地权重：`outputs/stage2-vae-seed42/checkpoints/best.pt` **26,062,789 bytes**；`final.pt` **26,062,893 bytes**，合计约49.71 MiB。含模型、Adam、配置、epoch、指标及RNG状态，SHA256在summary.json中；权重不提交Git。Smoke权重和阶段1权重同样本地保留。

## 下一阶段建议

先审查本轮的模糊生成与维度利用集中现象。可将当前结果作为固定VAE基线，阶段3仅实现并smoke验证CVAE，保持数据划分、主体结构、损失尺度及评价口径可比，不预设类别条件会改善清晰度。若希望改变观测方差、KL权衡或训练方案，需另行确认小规模对照和预算；当前无全面坍塌证据，不直接追加warm-up或大规模调参。方案锁定后再安排官方测试集最终评价。
