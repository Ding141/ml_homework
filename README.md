# 穿搭风格分类与时尚度回归

[实验报告](report.md) 记录四层 CNN 基线、Fashion10k 分组改进和扩充数据量三个阶段。训练入口位于 `src/`，分组和超参数定义在 [Fashion10k 配置](configs/fashion10k.toml)，实验汇总位于 `results/`。

## 准备环境和数据

在仓库根目录运行下列命令。实验使用 Python 3.12、PyTorch 2.7.0 和 TorchVision 0.22.0，GPU 版使用 CUDA 12.8。

```bash
python -m pip install -r requirements.txt
python -m zipfile -e datasets/fashion10k.zip datasets
python -m zipfile -e datasets/fashion_ex.zip datasets
```

两个 ZIP 各自带顶层数据集目录、图片、CSV 清单和数据说明。Fashion10k 共 10,000 张，FashionEx 共 73,129 张。解压后的路径是 `datasets/fashion10k/` 和 `datasets/fashion_ex/`。ZIP 与仓库放在一起，Git 提交记录其说明和校验值。 [SHA-256 校验清单](datasets/SHA256SUMS)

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

脚本默认可用时选择 CUDA，`--device cpu` 可切换到 CPU。`--exp` 可运行单独一组，`--models cnn` 或 `--models resnet18` 可只训一个扩展模型，`--epochs 1` 可先检查流程。运行产生的指标、权重和图表放入 `runs/`。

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

构建全量 StyleNet 对照时，将 `--archive` 和 `--stylenet` 都指向解压后的 StyleNet 目录，再用 `train_fashion_ex.py --data-root` 指定构建输出。`pack_datasets.py` 可以从包含两个已处理数据集的父目录重新生成 ZIP 和校验清单。
