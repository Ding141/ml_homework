# 穿搭风格分类与时尚度回归

[实验报告](report.md) 按四层 CNN 基线、网络与训练策略改动、扩充 FashionEx 数据三步记录过程与结果。源码位于 `src/`，已完成实验的指标和曲线位于 `results/`，可用于推理的权重位于 `weights/`。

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

# 从随机初始化开始比较核大小、深度、正则化和 ResNet-18
python src/improve.py

# FashionEx 上的四层 CNN 与 ResNet-18
python src/train_fashion_ex.py --batch-size 384

# 同 batch 的 Fashion10k 对照
python src/train_fashion_ex.py --data-root datasets/fashion10k --batch-size 384 --output-dir runs/fashion_ex_reference
```

脚本默认可用时选择 CUDA，`--device cpu` 可切换到 CPU。`--exp` 可运行单独一组，`--models cnn` 或 `--models resnet18` 可只训一个扩展模型，`--epochs 1` 可先检查流程。运行产生的指标、权重和图表放入 `runs/`。

## 图片推理

`--input` 接受一张图片、图片列表或一个目录。结果写成 `predictions.csv` 和 `examples.png`。

```bash
python src/demo.py --input datasets/fashion10k/images/test/fashion_09001.jpg
python src/demo.py --input /path/to/photos --checkpoint weights/resnet18_fashion_ex.pt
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
