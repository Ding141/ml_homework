# 穿搭风格分类与时尚度回归

项目输入一张整套穿搭照片，预测八类风格之一和 1–10 分的时尚度。报告、原始指标和图表都可直接阅读。 [三阶段主报告](report.md) · [ViT 补充报告](report_vit.md)

## 实验资料

| 实验 | 指标和资料 |
| --- | --- |
| 四层 CNN 基线与过拟合 | [30 轮对照](results/fashion10k/comparison.csv) · [100 轮对照](results/epoch100/comparison.csv) · [准确率曲线](results/fashion10k/accuracy.png) |
| Fashion10k 分组改进 | [42 个配置的验证结果](results/improvements/fashion10k/validation_comparison.csv) · [7 个入选配置的测试结果](results/improvements/fashion10k/test_comparison.csv) · [验证指标图](results/improvements/fashion10k/validation_tradeoffs.png) |
| 扩大训练数据量 | [三个数据规模的测试结果](results/fashion_ex/dataset_comparison.csv) · [FashionEx 样本审计](results/fashion_ex/data_audit.json) · [训练与验证曲线](results/fashion_ex/learning_curves.png) |
| ViT-Tiny/16 | [验证结果](results/vit/validation_comparison.csv) · [测试结果](results/vit/test_comparison.csv) · [验证曲线](results/vit/vit_curves.png) |

各阶段使用 Fashion10k 原 1,000 张测试图。分组改进和 ViT 表中的 `n` 是训练种子数，`_sd` 列是种子间样本标准差。CSV 中的 Accuracy、Macro-F1 和 Acc@1 采用 0–1 比率，MAE 和 RMSE 采用原评分的分值。逐轮、逐类和逐图结果位于对应实验目录。

## 准备环境和数据

复现实验时，将数据 ZIP 放在 `datasets/`，再从仓库根目录运行下列命令。实验使用 Python 3.12、PyTorch 2.7.0 和 TorchVision 0.22.0，GPU 版使用 CUDA 12.8。

```bash
python -m pip install -r requirements.txt
python -m zipfile -e datasets/fashion10k.zip datasets
python -m zipfile -e datasets/fashion_ex.zip datasets
```

两个 ZIP 各自带顶层数据集目录、图片、CSV 清单和数据说明。Fashion10k 共 10,000 张，FashionEx 共 73,129 张。解压后的路径是 `datasets/fashion10k/` 和 `datasets/fashion_ex/`。 [SHA-256 校验清单](datasets/SHA256SUMS)

## 运行实验

```bash
# 四层 CNN 五组原始实验
python src/train.py --exp all
python src/train.py --exp all --epochs 100 --output-dir runs/epoch100

# FashionEx 上的四层 CNN 与 ResNet-18
python src/train_fashion_ex.py --batch-size 384

# 同 batch 的 Fashion10k 对照
python src/train_fashion_ex.py --data-root datasets/fashion10k --batch-size 384 --output-dir runs/fashion_ex_reference
```

三个训练入口共用模型、训练循环和指标模块。脚本默认在 CUDA 可用时选择 GPU，`--device cpu` 可切换到 CPU。运行产生的指标、权重和图表写入 `runs/`。 [模型](src/model.py) · [训练循环](src/training.py) · [分组配置](configs/fashion10k.toml)

### Fashion10k 分组实验

`src/fashion10k.py` 共用现有的数据和训练循环。默认以种子 42、43、44 分别训练 40 轮，batch size 128。划分使用原 9,000 张训练图中的 8,100 张训练和 900 张验证图。遮挡和整图重建组将 40 轮分为 10 轮预训练和 30 轮监督微调。DINOv2 组按固定的上游源码版本载入官方权重。 [TorchVision ResNet-18](https://docs.pytorch.org/vision/stable/models/generated/torchvision.models.resnet18.html) · [DINOv2](https://github.com/facebookresearch/dinov2)

```bash
python src/fashion10k.py --group kernels depth regularization balance
python src/fashion10k.py --group transfer score input encoder mask curriculum
python src/fashion10k.py --group transfer224
python src/fashion10k.py --group combined
python src/fashion10k.py --variants cnn4 kernel7 resnet_random imagenet mask25 dinov2_frozen dinov2_last2 --refit
python src/fashion10k_results.py --output runs/fashion10k_summary
```

每次训练写入 `runs/fashion10k/validation/<方案>/seed-<种子>/`，包含权重、逐轮指标、逐图预测和配置。重复运行时跳过配置相符的已完成实验。`--refit` 读取相同种子的已选轮次，用 9,000 张训练图复训后评估 1,000 张测试图，产物写入同目录下的 `test/`。已解压的其他位置可通过 `--data-root` 指定。

### ViT 补充实验

同一个 ViT-Tiny/16 比较从头训练、冻结官方 DeiT-Tiny 主干和全网微调。训练、复训和汇总沿用上面的入口，通过 `--group vit --output-dir runs/fashion10k_vit` 指定分组和输出目录。 [ViT 报告与完整命令](report_vit.md)

## 图片推理

`--input` 接受一张图片、图片列表或一个目录。结果写成 `predictions.csv` 和 `examples.png`。

```bash
python src/demo.py --input datasets/fashion10k/images/test/fashion_09001.jpg
python src/demo.py --input /path/to/photos --checkpoint weights/resnet18_fashion_ex.pt
python src/demo.py --input /path/to/photos --checkpoint runs/fashion10k/test/dinov2_frozen/seed-42/selected.pt
```

内置的 [Fashion10k Exp 3](weights/exp3_fashion10k.pt)、[FashionEx 四层 CNN](weights/cnn_fashion_ex.pt) 和 [FashionEx ResNet-18](weights/resnet18_fashion_ex.pt) 权重均为从头训练所得。

## 重建数据

`build_fashion_ex.py` 接受官方 Fashion144k 压缩包或解压目录。`--metadata` 使用 FashionEx ZIP 中的 `metadata/`，`--stylenet` 指定原 StyleNet 目录，Fashion10k ZIP 中的 `official_scores.csv` 用于对齐原测试集。 [Fashion144k 官方数据](https://esslab.jp/~ess/data/fashion144k/) · [StyleNet 官方数据](https://esslab.jp/~ess/data/fashion144k_stylenet/)

```bash
python src/build_fashion_ex.py --archive /path/to/Fashion144k_v1.tar.gz \
  --metadata datasets/fashion_ex/metadata --stylenet /path/to/Fashion144k_stylenet_v1 \
  --output-dir runs/fashion_ex_rebuilt
```

构建全量 StyleNet 对照时，将 `--archive` 和 `--stylenet` 都指向解压后的 StyleNet 目录，再用 `train_fashion_ex.py --data-root` 指定构建输出。
