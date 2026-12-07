# Fashion10k 穿搭预测 · ViT 补充实验

输入整套穿搭照片，同时预测八类风格和 1–10 分的时尚度。本实验用同一个 ViT-Tiny/16 比较随机初始化、冻结 ImageNet 主干和全网微调，观察 Fashion10k 上从头学习和迁移学习各自能达到的效果。既有三阶段实验见 [主报告](report.md)。

## 1. 模型与训练

将 128×128 RGB 图像切成 64 个 16×16 的图块，每块线性投影到 192 维。加入可学习的分类 token 和绝对位置编码后，65 个 token 进入 12 个 Transformer 编码块。每块使用 3 头自注意力、宽度为 768 的 GELU 前馈层以及残差连接。取最后一层的分类 token，投影到 256 维，再接原 Exp 3 的两个 64 维任务头。 [ViT 原论文](https://arxiv.org/abs/2010.11929) · [ViT 实现](src/vit.py)

| 方案 | 初始化 | 参与更新的层 | 可训练参数 |
| --- | --- | --- | ---: |
| ViT 随机初始化 | 随机权重 | 全部 | 558.2 万 |
| ViT 冻结主干 | 官方 DeiT-Tiny ImageNet-1K | 投影和双任务头 | 8.3 万 |
| ViT 全网微调 | 官方 DeiT-Tiny ImageNet-1K | 全部 | 558.2 万 |

三组都有 5,581,961 个参数，单张输入约 0.374G MACs。迁移组使用原作者发布的监督训练版 DeiT-Tiny 权重，保留分类 token 的位置编码，将图块位置编码从 14×14 双三次插值到 8×8。Fashion10k 的两项输出均来自新任务头。 [DeiT 原论文](https://proceedings.mlr.press/v139/touvron21a.html) · [官方权重定义](https://github.com/facebookresearch/deit/blob/main/models.py#L611)

沿用 Fashion10k 的 8,100 张训练图、900 张验证图以及 1,000 张测试图。训练时随机水平翻转并加轻微仿射和亮度扰动。三组使用 RTX 5090、CUDA BF16、batch 128、AdamW、权重衰减 0.05 和 Dropout 0.1，各训练 40 轮。可训练编码器的学习率上限为 0.0002，投影与双头为 0.001，采用 3 轮线性预热和余弦衰减，末轮达到上限的 5%。风格使用交叉熵，时尚度映射至 0–1 后使用 MSE，两项损失等权。 [分组配置](configs/fashion10k.toml) · [验证划分](results/improvements/validation_split.csv)

每组使用种子 42、43、44，按验证集 `Macro-F1 − MAE / 9` 分别选轮次，再用原 9,000 张训练图复训到对应轮次。回归评估还原至 1–10 分，Acc@1 表示误差不超过 1 分的比例。表中的波动为种子间样本标准差。

## 2. 验证与测试结果

### 验证集

| 方案 | Accuracy ↑ | Macro-F1 ↑ | MAE（分）↓ | 选中轮次 42/43/44 |
| --- | ---: | ---: | ---: | ---: |
| ViT 随机初始化 | 26.0 ± 1.0% | 0.1173 ± 0.0054 | 2.216 ± 0.006 | 36/35/36 |
| ViT 冻结主干 | 25.9 ± 1.3% | 0.1891 ± 0.0047 | 2.206 ± 0.030 | 33/20/29 |
| ViT 全网微调 | 28.3 ± 0.4% | 0.2252 ± 0.0078 | 2.174 ± 0.025 | 17/22/24 |

![三种 ViT 的三种子平均验证曲线](results/vit/vit_curves.png)

[逐种子验证指标](results/vit/validation_runs.csv) · [逐轮记录](results/vit/validation_history.csv)

### 1,000 张测试图

| 方案 | Accuracy ↑ | Macro-F1 ↑ | MAE（分）↓ | RMSE（分）↓ | Acc@1 ↑ |
| --- | ---: | ---: | ---: | ---: | ---: |
| ViT 随机初始化 | 26.0 ± 0.8% | 0.1183 ± 0.0017 | 2.170 ± 0.003 | 2.585 ± 0.007 | 25.1 ± 0.2% |
| ViT 冻结主干 | 26.5 ± 0.8% | 0.1788 ± 0.0046 | 2.150 ± 0.015 | 2.558 ± 0.013 | 25.5 ± 0.7% |
| ViT 全网微调 | 26.7 ± 1.2% | 0.2055 ± 0.0153 | 2.143 ± 0.008 | 2.561 ± 0.014 | 25.3 ± 2.0% |

[逐种子测试指标](results/vit/test_runs.csv) · [逐类结果](results/vit/test_per_style.csv) · [逐图预测](results/vit/test_predictions.csv)

### 同一测试集上的既有参照

主报告的输入尺寸、训练配方和预训练来源随模型变化。上面三组 ViT 使用相同结构和训练预算，便于观察初始化和微调方式的影响。 [主报告的测试汇总](results/improvements/fashion10k/test_comparison.csv)

| 既有参照 | 输入边长 | Accuracy ↑ | Macro-F1 ↑ | MAE（分）↓ |
| --- | ---: | ---: | ---: | ---: |
| 四层 3×3 CNN | 128 | 26.7% | 0.1130 | 2.162 |
| ImageNet ResNet-18 全网微调 | 128 | 25.0% | 0.1916 | 2.165 |
| 冻结 DINOv2 ViT-S/14 | 224 | 31.9% | 0.2488 | 2.056 |
| DINOv2 ViT-S/14 微调末两块 | 224 | 34.5% | 0.2474 | 2.106 |

## 3. 结论

- **从头训练的 ViT 与四层 CNN 基线接近。** 两者的测试 Macro-F1 分别为 0.1183 和 0.1130，准确率分别为 26.0% 和 26.7%。ViT 到第 40 轮的训练准确率为 28.8%，测试集的 Formal 和 Sports 召回率均为 0。
- **ImageNet 初始化改善了类别平均表现。** 冻结主干时仅训练约 8.3 万参数，测试 Macro-F1 为 0.1788。全网微调后达到 0.2055，MAE 为 2.143 分。微调组的 Formal 和 Sports 召回率分别为 13.1% 和 5.0%，两类在测试集分别有 28 张和 20 张。
- **较明确的收益出现在 Macro-F1。** 全网微调相对从头训练，测试 Macro-F1 提高 0.0873，准确率提高 0.7 个百分点，MAE 降低 0.028 分。对相同的 1,000 张测试图做 10,000 次配对自助抽样，每次取三种子差值的平均。Macro-F1 增益的 95% 区间为 0.065–0.110，准确率和 MAE 差值的区间均跨过零。
- **微调的最佳权重出现在中段。** 三个种子在第 17、22、24 轮选中权重。到第 40 轮，训练准确率升至 75.9%，验证 Macro-F1 从选中轮次的平均 0.2252 回落至 0.2056。主报告的冻结 DINOv2 在同一测试集达到 0.2488 的 Macro-F1 和 2.056 分的 MAE，仍领先本轮三组 ViT。

## 复现

```bash
python src/fashion10k.py --group vit --output-dir runs/fashion10k_vit
python src/fashion10k.py --group vit --output-dir runs/fashion10k_vit --refit
python src/fashion10k_results.py --runs runs/fashion10k_vit --output results/vit
python src/demo.py --input datasets/fashion10k/images/test/fashion_09002.jpg \
  --checkpoint runs/fashion10k_vit/test/vit_tiny_finetune/seed-42/selected.pt
```

预训练组首次运行时通过 PyTorch 缓存取得官方权重。已解压的数据如果在其他目录，可用 `--data-root` 指定。各次训练的逐轮指标、逐图预测和可用于 `demo.py` 的权重位于 `runs/fashion10k_vit/`。
