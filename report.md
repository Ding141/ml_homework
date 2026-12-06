# 穿搭风格分类与时尚度回归

输入一张整套穿搭照片，同时预测八类风格之一和 1–10 分的时尚度。实验先建立四层 CNN 基线，再测试结构和训练策略，最后扩大数据量，重训四层 CNN 与 ResNet-18。三轮使用同一份 1,000 张测试图。主要模型均从随机初始化开始训练。

## 1. 四层 CNN 基线

### 问题与架构

先检验分类和回归能否共用图像特征。Fashion10k 从 Fashion144k 的 StyleNet 子集取得 9,000 张训练图和 1,000 张测试图。风格为 Bohemian、Casual、Chic、Classic、Formal、Sports、Urban 和 Vintage。时尚度使用原作者按发帖月份处理点赞数后发布的 1–10 分标签。 [Fashion144k](https://esslab.jp/~ess/data/fashion144k/) · [StyleNet](https://esslab.jp/~ess/data/fashion144k_stylenet/)

输入图转为 RGB，缩放到 128 × 128，像素除以 255。四个卷积模块各含 3×3 卷积、ReLU 和 2×2 最大池化，通道数依次为 32、64、128、256。全局平均池化得到 256 维向量，再经两个 64 维任务头输出分类分数与回归值。分类用交叉熵，回归将评分映射到 0–1，使用 Sigmoid 输出和 MSE。联合训练时将两项损失相加。

五组均用 Adam、学习率 0.001、batch 64、种子 42，训练 30 轮。训练图随机水平翻转，测试使用固定预处理。预测分数还原到 1–10 后计算 MAE 和 RMSE。Acc@1 是误差不超过 1 分的比例。 [模型](src/model.py) · [训练代码](src/train.py)

### 第 30 轮测试结果

| 实验 | 任务头结构 | Accuracy ↑ | Macro-F1 ↑ | MAE（分）↓ | RMSE（分）↓ | Acc@1 ↑ |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Exp 1 | 只做分类 | 26.9% | 0.1053 | — | — | — |
| Exp 2 | 只做回归 | — | — | 2.140 | 2.566 | 26.9% |
| Exp 3 | 共用 CNN，任务头独立 | 26.3% | 0.0978 | 2.194 | 2.584 | 22.5% |
| Exp 4 | 分类的 64 维特征拼到回归最后一层 | 25.2% | 0.0953 | 2.181 | 2.592 | 24.7% |
| Exp 5 | 回归的 64 维特征拼到分类最后一层 | 26.8% | 0.1040 | 2.186 | 2.595 | 24.6% |

![分类准确率曲线](results/fashion10k/accuracy.png)

![时尚度 Acc@1 曲线](results/fashion10k/acc_at_1.png)

### 分析

两个任务单独训练时各自的主指标最好。Exp 4 的 MAE 比 Exp 3 低 0.013 分，RMSE 略升。Exp 5 在双任务组中的分类准确率和 Macro-F1 最高。

全部猜训练集最多的 Casual 可得 23.7% 的测试准确率。Exp 3 有 97.2% 的测试预测落在 Casual 和 Chic，Formal 与 Sports 的召回率均为 0。回归输出也偏向中间分数，Exp 3 的预测范围为 4.34–6.77 分，训练均分常数参照的 MAE 为 2.224 分。

同配置延长至 100 轮后，Exp 3 的训练准确率从 27.8% 升到 99.1%，测试准确率从 26.3% 降到 18.2%。Exp 2 的训练 MAE 从 2.064 降至 0.418 分，测试 MAE 从 2.140 升至 2.475 分。这两组的训练与测试差距说明继续增加轮数出现了过拟合。 [30 轮结果](results/fashion10k/comparison.csv) · [100 轮结果](results/epoch100/comparison.csv) · [分类损失曲线](results/epoch100/cross_entropy.png)

## 2. 调整网络和训练策略

### 问题与架构

接下来检查更大的卷积核、更深的网络和正则化能否提高验证表现。从原 9,000 张训练图分出 900 张验证图。每组至多 40 轮，按验证集的 `Macro-F1 − MAE / 9` 选择权重，连续 12 轮没有改善时早停。

四层 CNN 分别尝试首层 5×5、保留四次池化并增加到七个卷积层、加入增强与正则化。增强包括轻微缩放、平移和亮度变化，正则化使用 Dropout 0.25 与 AdamW 权重衰减 0.01。类别加权在这个配置上按训练类频次的逆平方根加权交叉熵。

ResNet-18 以 7×7 卷积和最大池化开头，四个阶段各含两个残差块。每个块有两个 3×3 卷积，跳连将块输入加回输出。四个阶段的通道数为 64、128、256、512。池化后将 512 维投影到 256 维，再接 Exp 3 的两个任务头。编码器与新任务头的学习率分别为 0.0003 和 0.001。 [消融实验代码](src/improve.py)

### 从头训练的验证结果

| 方案 | Accuracy ↑ | Macro-F1 ↑ | MAE（分）↓ |
| --- | ---: | ---: | ---: |
| 原四层 CNN | 27.4% | 0.1185 | 2.219 |
| 首层 5×5 | 26.7% | 0.1484 | 2.229 |
| 七层 3×3 CNN | 23.8% | 0.0480 | 2.229 |
| 四层 CNN 加增强与正则化 | 25.3% | 0.1076 | 2.210 |
| 上一组再加类别权重 | 25.7% | 0.1274 | 2.221 |
| 随机初始化 ResNet-18 | 23.9% | 0.1677 | 2.233 |

### 分析

首层改用 5×5 后，Macro-F1 上升，准确率和 MAE 略逊。七层普通 CNN 补跑到 40 轮后，验证准确率仍为 23.8%，训练损失从第 10 轮的 1.968 只降到 1.967。类别加权增加了部分风格的召回，Formal 和 Sports 仍未识别成功。 [逐类验证结果](results/improvements/validation_per_style.csv) · [七层 CNN 复查](results/improvements/deep7_full/validation_comparison.csv)

选定轮次后用原 9,000 张训练图复训。四层基线的测试 Accuracy、Macro-F1、MAE 为 25.6%、0.0980、2.195 分。随机初始化 ResNet-18 为 23.7%、0.1835、2.212 分，分类能力分布到更多类别，整体命中率偏低。作为参考，ImageNet 初始化并将回归 MSE 加权四倍的 ResNet-18 达到 29.9%、0.2269 和 2.113 分。 [验证结果](results/improvements/validation_comparison.csv) · [复训测试结果](results/improvements/test_comparison.csv)

## 3. 扩大数据量后重新训练

### 问题与处理

Fashion10k 原先控制了样本数。本轮从完整 Fashion144k 选取只命中一个目标风格、有 1–10 分评分的图片。73,163 张候选中，剔除 1 张无法解码图和 33 张像素重复相关图片，得到 73,129 张。验证和训练按类别划分，并沿用 Fashion10k 的原测试图。另用全量 StyleNet 做同来源扩样本的对照。

| 数据集 | 训练 | 验证 | 测试 |
| --- | ---: | ---: | ---: |
| Fashion10k 对照 | 8,100 | 900 | 1,000 |
| 全量 StyleNet | 24,075 | 2,674 | 1,000 |
| FashionEx | 64,917 | 7,212 | 1,000 |

两种网络共享 Exp 5 的任务头和训练设置。四层 CNN 保持首轮的结构，ResNet-18 用残差主干提取图像特征。两者均从随机权重开始。用 Adam、学习率 0.001 和随机水平翻转，在 RTX 5090 上用 BF16 训练。测速后将 batch 提至 384，最多 30 轮，并按验证集综合分选取权重。 [扩展训练](src/train_fashion_ex.py) · [数据构建](src/build_fashion_ex.py)

### 同一测试集上的结果

| 训练数据 | 模型 | 选中轮次 | Accuracy ↑ | Macro-F1 ↑ | MAE（分）↓ | RMSE（分）↓ | Acc@1 ↑ |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Fashion10k | 四层 CNN | 11 | 24.2% | 0.0815 | 2.212 | 2.615 | 21.8% |
| Fashion10k | ResNet-18 | 28 | 19.2% | 0.1337 | 2.210 | 2.635 | 24.1% |
| 全量 StyleNet | 四层 CNN | 9 | 24.8% | 0.0848 | 2.200 | 2.620 | 25.4% |
| 全量 StyleNet | ResNet-18 | 17 | 27.1% | 0.1444 | 2.167 | 2.581 | 24.8% |
| FashionEx | 四层 CNN | 26 | 26.1% | 0.1082 | 2.141 | 2.548 | 26.5% |
| FashionEx | ResNet-18 | 20 | 24.4% | 0.1683 | 2.133 | 2.541 | 25.8% |

![FashionEx 训练与验证曲线，圆点标出选中轮次](results/fashion_ex/learning_curves.png)

### 分析

相对同 batch 的 Fashion10k 对照，扩充后四层 CNN 的准确率提高 1.9 个百分点、MAE 降低 0.072 分，ResNet-18 的准确率提高 5.2 个百分点、MAE 降低 0.076 分。ResNet-18 从全量 StyleNet 扩到 FashionEx 后，Macro-F1 与 MAE 改善，准确率从 27.1% 降到 24.4%。FashionEx 同时增加了样本数和照片来源，且每轮参数更新次数增多。

FashionEx 训练集中的 Casual 和 Chic 共占 63.8%，测试集中共占 46.0%。四层 CNN 依然漏掉全部 Formal 和 Sports。ResNet-18 识别对了 28 张 Formal 中的 2 张，依然漏掉 Sports。两个模型在这份测试集上的优势分别是四层 CNN 的整体命中率和 ResNet-18 的类别平均表现。 [三个规模的完整结果](results/fashion_ex/dataset_comparison.csv) · [四层 CNN 逐类结果](results/fashion_ex/cnn/per_style.csv) · [ResNet-18 逐类结果](results/fashion_ex/resnet18/per_style.csv)

例如测试图 `fashion_09002.jpg` 的风格为 Chic，原评分 6 分。两个模型均预测 Chic，预测得分分别为 6.21 和 6.39。另一张 `fashion_09001.jpg` 的原评分为 3 分，两组都给出了偏高的预测。 [四层 CNN 逐图预测](results/fashion_ex/cnn/test_predictions.csv) · [ResNet-18 逐图预测](results/fashion_ex/resnet18/test_predictions.csv)
