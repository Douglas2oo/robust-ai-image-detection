# 格式对齐实验：从数据源头检验格式捷径

本文在运行前写定，运行后只追加结果，不修改预测与判定标准。

## 动机

训练集的真实图全部是 JPEG，SD1.4 生成图全部是 512×512 PNG。前面的分析认为，无增强模型学到了"是否经过 JPEG 压缩"这条捷径：

- 前 2 个 JPEG 退化方向上，无增强分类头的权重占比为 5.1%，随机方向期望为 0.26%
- JPEG 50 下 SD1.4 平衡准确率从 95.6% 降到 69.1%，但 AUROC 仍为 96.5%
- 只投影掉 2 个 JPEG 方向的 DSP-JPEG 就能恢复到 93.5%

DSP 是在特征层面绕开捷径。如果捷径确实来自训练数据的格式偏差，那么在数据层面消除偏差应该得到同样的效果。这是对诊断的独立检验。

## 唯一改动

训练时，每张生成图按训练集真实图的 JPEG 质量和色度子采样的经验分布随机抽一对，压缩一次；4 个视图各抽一次。其余全部不变：

- 真实图不变
- 验证集不变，温度、阈值、超参数和 DSP 子空间仍由原验证集确定
- 测试集和外部集不变，直接复用已有特征缓存
- 编码器、线性头、超参数网格、种子、早停规则不变
- 尺寸偏差暂不处理，避免同时改两个变量

质量分布由 `scripts/estimate_jpeg_quality.py` 从 JPEG 文件头的量化表估计，不解码像素。

## 新增实验

- `clip_align`：格式对齐，无增强，无 DSP
- `clip_align_dsp-jpeg`：格式对齐，加 DSP-JPEG，k 从 0、2、8、32 中由验证集选择

## 预先写下的预测与判定标准

| 编号 | 预测 | 判定标准 |
|---|---|---|
| P1 | 捷径消失 | `clip_align` 在前 2 个 JPEG 退化方向上的权重占比低于 1.0% |
| P2 | 不做增强也能恢复 JPEG 鲁棒性 | `clip_align` 在 SD1.4 JPEG 50 下平衡准确率不低于 90.0% |
| P3 | 数据层面与特征层面消除的是同一个东西 | `clip_align_dsp-jpeg` 在至少 2 个种子上选出 k=0，或未见生成器 8 种条件平均与 `clip_align` 相差小于 1.0 个百分点 |
| P4 | 原图泛化不受损 | `clip_align` 未见生成器原图平均不低于 74.7% |

解读：

- P1 至 P3 都成立：捷径来自格式偏差，DSP-JPEG 去掉的正是它
- P1 成立而 P2 不成立：JPEG 失效还有格式偏差以外的原因
- P4 不成立：压缩生成图也抹掉了一部分真实的生成伪影，代价与数据增强类似，需要如实报告

判定由 `scripts/check_alignment.py` 机械完成。外部集每个只有 2,000 张，1 个百分点以内的差距不解读。

## 运行

```bash
cd ~/robust-ai-image-detection      # 服务器上的代码目录
mkdir -p logs
jid=$(sbatch --parsable slurm/06_align_quality.sbatch)
sbatch --dependency=afterok:$jid slurm/07_align_train.sbatch
```

产物全部在个人目录：

- `$RESULTS/format_alignment/real_jpeg_quality.json` 与 `.details.csv`：质量分布与格式审计
- `$FEATS/train_align.pt`：格式对齐后的训练特征
- `$RUNS/clip_align`、`$RUNS/clip_align_dsp-jpeg`：训练好的线性头
- `$RESULTS/align/summary.csv`、`compare_*.md`、`predictions.md`：评测结果与预测对照

## 结果

运行后追加。
