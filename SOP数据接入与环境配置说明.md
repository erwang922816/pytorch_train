# Stanford Online Products 数据接入与环境配置说明

## 1. 推荐放置目录

建议把 `Stanford Online Products` 数据集放到项目目录下的 `data/` 中，最终结构如下：

```text
/Users/zhoutao/PycharmProjects/pytorch_train/
├── data/
│   └── Stanford_Online_Products/
│       ├── Ebay_train.txt
│       ├── Ebay_test.txt
│       ├── bicycle_final/
│       ├── chair_final/
│       ├── toaster_final/
│       └── ...
├── train.py
├── test.py
└── ...
```

推荐的完整数据根目录是：

```text
/Users/zhoutao/PycharmProjects/pytorch_train/data/Stanford_Online_Products
```

后续命令都默认按这个路径来写。

## 2. 数据接入方式

当前项目已经支持 `Stanford Online Products` 官方标注格式，并新增了专门的数据集类：

- [datasets/stanford_online_products.py](/Users/zhoutao/PycharmProjects/pytorch_train/datasets/stanford_online_products.py:1)

训练和测试元数据文件要求为：

- `Ebay_train.txt`
- `Ebay_test.txt`

项目内部会自动解析这两个文件，不需要你再额外转换成 `train/query/gallery` 目录格式。

如果你希望在代码层检查数据是否完整，可以运行：

```bash
cd /Users/zhoutao/PycharmProjects/pytorch_train
./venv/bin/python scripts/prepare_sop.py --root data
```

如果后面确认网络环境允许，并且你想直接在机器上尝试自动下载，也可以运行：

```bash
./venv/bin/python scripts/prepare_sop.py --root data --download
```

注意：

- 这个自动下载依赖 Stanford 官方 `ftp` 地址
- 某些网络环境下 `ftp` 可能不可用
- 所以更推荐你手动下载并解压后放入 `data/Stanford_Online_Products`

## 3. 首轮推荐实验配置

建议你第一轮先跑最稳的基线：

- 模型：`ResNet50`
- 注意力模块：无
- 损失函数：`CrossEntropy + Triplet Loss`
- 预训练：使用 `ImageNet` 预训练权重
- 优化器：`AdamW`
- 学习率调度：`CosineAnnealingLR`

推荐参数如下：

| 参数 | 建议值 |
| --- | --- |
| `model-name` | `resnet50_retrieval` |
| `dataset-type` | `sop` |
| `embedding-dim` | `512` |
| `epochs` | `30` |
| `batch-size` | `32` |
| `identities-per-batch` | `8` |
| `instances-per-identity` | `4` |
| `lr` | `3e-4` |
| `weight-decay` | `1e-4` |
| `margin` | `0.2` |
| `optimizer` | `adamw` |
| `scheduler` | `cosine` |
| `loss-type` | `joint` |

这一组参数的目标不是一开始就追求最优，而是优先保证：

- 训练流程先跑通
- 能产出稳定的 `mAP` 与 `Recall@K`
- 为后续 `SE` / `CBAM` 对比实验建立统一基线

## 4. 直接可用的训练命令

如果数据已经放在推荐目录中，可以直接执行：

```bash
cd /Users/zhoutao/PycharmProjects/pytorch_train

./venv/bin/python train.py \
  --data-root /Users/zhoutao/PycharmProjects/pytorch_train/data/Stanford_Online_Products \
  --dataset-type sop \
  --model-name resnet50_retrieval \
  --pretrained \
  --loss-type joint \
  --optimizer adamw \
  --scheduler cosine \
  --embedding-dim 512 \
  --epochs 30 \
  --lr 3e-4 \
  --weight-decay 1e-4 \
  --margin 0.2 \
  --batch-size 32 \
  --identities-per-batch 8 \
  --instances-per-identity 4 \
  --num-workers 4 \
  --output-dir outputs/sop_resnet50_baseline
```

## 5. 已经帮你配好的脚本

项目里新增了以下脚本：

- [scripts/train_sop_baseline.sh](/Users/zhoutao/PycharmProjects/pytorch_train/scripts/train_sop_baseline.sh:1)
- [scripts/train_sop_smoke_test.sh](/Users/zhoutao/PycharmProjects/pytorch_train/scripts/train_sop_smoke_test.sh:1)
- [scripts/train_sop_ultra_smoke_test.sh](/Users/zhoutao/PycharmProjects/pytorch_train/scripts/train_sop_ultra_smoke_test.sh:1)
- [scripts/train_sop_se.sh](/Users/zhoutao/PycharmProjects/pytorch_train/scripts/train_sop_se.sh:1)
- [scripts/train_sop_cbam.sh](/Users/zhoutao/PycharmProjects/pytorch_train/scripts/train_sop_cbam.sh:1)
- [scripts/eval_sop_baseline.sh](/Users/zhoutao/PycharmProjects/pytorch_train/scripts/eval_sop_baseline.sh:1)
- [scripts/visualize_sop_baseline.sh](/Users/zhoutao/PycharmProjects/pytorch_train/scripts/visualize_sop_baseline.sh:1)
- [scripts/visualize_sop_se.sh](/Users/zhoutao/PycharmProjects/pytorch_train/scripts/visualize_sop_se.sh:1)
- [scripts/visualize_sop_cbam.sh](/Users/zhoutao/PycharmProjects/pytorch_train/scripts/visualize_sop_cbam.sh:1)

如果数据放在默认路径，那么你只需要运行：

```bash
cd /Users/zhoutao/PycharmProjects/pytorch_train
bash scripts/train_sop_baseline.sh
```

如果你想先快速验证训练流程是否正常，建议先跑 smoke test：

```bash
cd /Users/zhoutao/PycharmProjects/pytorch_train
bash scripts/train_sop_smoke_test.sh
```

这个脚本的目标不是获得可用结果，而是快速检查：

- 数据读取是否正常
- `ResNet50` 前向是否正常
- 联合损失是否正常
- 训练和评估流程是否能够完整跑通

如果你是在本机 Mac 上，只想尽快看到整条链路是否跑通，建议直接跑 ultra smoke test：

```bash
cd /Users/zhoutao/PycharmProjects/pytorch_train
bash scripts/train_sop_ultra_smoke_test.sh
```

这个版本会进一步限制：

- 只训练 `2` 个 batch
- 只评估 `64` 个 query 样本
- 只评估 `128` 个 gallery 样本
- `num-workers=0`

它最适合本机快速验收：

- 模型是否能前向
- 损失是否能回传
- 评估是否能结束
- checkpoint 是否能保存

说明：

- smoke test 默认不加载 `ImageNet` 预训练权重
- 这样可以避免因为网络问题或本机 SSL 证书问题导致冒烟测试失败
- 正式训练时仍然建议使用 `--pretrained`

如果数据在其他路径，也可以传参：

```bash
bash scripts/train_sop_baseline.sh /你的/SOP/路径
```

## 6. 评估命令

基线训练完成后，评估命令如下：

```bash
cd /Users/zhoutao/PycharmProjects/pytorch_train
bash scripts/eval_sop_baseline.sh
```

如果 checkpoint 在别的位置：

```bash
bash scripts/eval_sop_baseline.sh \
  /Users/zhoutao/PycharmProjects/pytorch_train/data/Stanford_Online_Products \
  /Users/zhoutao/PycharmProjects/pytorch_train/outputs/sop_resnet50_baseline/best.pth
```

## 7. 可视化命令

```bash
cd /Users/zhoutao/PycharmProjects/pytorch_train
bash scripts/visualize_sop_baseline.sh
```

可视化结果默认输出到：

```text
/Users/zhoutao/PycharmProjects/pytorch_train/outputs/vis_sop_baseline
```

在 AutoDL 上，baseline 训练完成后可以运行：

```bash
cd /root/pytorch_train
bash scripts/visualize_sop_baseline.sh \
  /root/autodl-tmp/Stanford_Online_Products \
  /root/pytorch_train/outputs/sop_resnet50_baseline/best.pth
```

可视化脚本会生成：

- `outputs/vis_sop_baseline/retrieval_results/*.png`
- `outputs/vis_sop_baseline/feature_projection.png`
- `outputs/vis_sop_baseline/metrics.csv`

SE 和 CBAM 模型对应运行：

```bash
bash scripts/visualize_sop_se.sh \
  /root/autodl-tmp/Stanford_Online_Products \
  /root/pytorch_train/outputs/sop_resnet50_se/best.pth

bash scripts/visualize_sop_cbam.sh \
  /root/autodl-tmp/Stanford_Online_Products \
  /root/pytorch_train/outputs/sop_resnet50_cbam/best.pth
```

## 8. 还需要配置的环境

目前你的项目环境还没有安装下面这些关键依赖：

- `torch`
- `torchvision`
- `numpy`
- `Pillow`
- `matplotlib`
- `tqdm`

因此你现在还需要完成 Python 运行环境配置。

### 8.1 推荐使用当前项目自带 venv

项目里已经有：

```text
/Users/zhoutao/PycharmProjects/pytorch_train/venv
```

建议直接在这个虚拟环境里安装依赖。

### 8.2 安装基础依赖

先进入项目目录：

```bash
cd /Users/zhoutao/PycharmProjects/pytorch_train
```

然后执行：

```bash
./venv/bin/python -m pip install --upgrade pip
./venv/bin/pip install -r requirements.txt
```

对应依赖文件是：

- [requirements.txt](/Users/zhoutao/PycharmProjects/pytorch_train/requirements.txt:1)

### 8.3 关于 PyTorch 安装

如果你是：

- Apple 芯片 Mac
- 没有 NVIDIA GPU

那么直接安装 `torch` 和 `torchvision` 的 CPU/MPS 版本即可。

如果你是在 Linux + NVIDIA CUDA 环境下训练，则最好按你的 CUDA 版本单独安装官方对应版本的 `torch`。

### 8.4 建议额外安装的工具

虽然当前代码不是强依赖，但为了后续论文实验更方便，建议再补这些：

- `tensorboard`
- `pandas`
- `scikit-learn`
- `faiss-cpu`

推荐命令：

```bash
./venv/bin/pip install tensorboard pandas scikit-learn faiss-cpu
```

它们的作用分别是：

- `tensorboard`：看训练曲线
- `pandas`：整理实验结果表
- `scikit-learn`：后续做更丰富的特征可视化
- `faiss-cpu`：后续做更高效的向量检索

## 9. 首轮实验建议顺序

建议你按这个顺序跑：

1. `ResNet50 baseline`
2. `ResNet50 + SE`
3. `ResNet50 + CBAM`
4. `Triplet` 与 `Joint Loss` 对比

也就是：

```bash
bash scripts/train_sop_baseline.sh
bash scripts/train_sop_se.sh
bash scripts/train_sop_cbam.sh
```

## 10. 你现在最少需要做的事

如果想尽快开跑，最少只做这四步：

1. 把 `Stanford Online Products` 放到  
   `/Users/zhoutao/PycharmProjects/pytorch_train/data/Stanford_Online_Products`
2. 执行  
   `./venv/bin/python -m pip install --upgrade pip`
3. 执行  
   `./venv/bin/pip install -r requirements.txt`
4. 执行  
   `bash scripts/train_sop_baseline.sh`

做到这一步，首轮基线实验就可以开始了。
