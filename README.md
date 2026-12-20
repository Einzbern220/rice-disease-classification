# 水稻病害识别：叶部分类、田间检测与田间分割准备

基于 PyTorch 的水稻病虫害识别项目，包含：

- 单叶近景图片的 8 类分类器（ResNet18）；
- 田间近景图片的 6 类病虫害目标检测器（YOLO11n，输出检测框和预警信息）；
- 水稻与杂草像素级区分的数据和训练路线（准备阶段，见 [`rice_weed/README.md`](rice_weed/README.md)）。

Git 历史不包含原始数据集和模型权重；训练产物保存在本地 `runs/`，公开权重放在 Releases。

- GitHub 仓库：https://github.com/Einzbern220/rice-disease-classification
- 当前模型与最小推理包：[Release v0.2.0](https://github.com/Einzbern220/rice-disease-classification/releases/tag/v0.2.0)
- 历史版本 v0.1.0 仍保有自己的原始许可记录。

![8 个类别样例](docs/class_preview.jpg)

*类别样例由本地数据抽样拼接，数据来源见下方“数据来源与引用”。*

## 仓库内容

| 文件 | 作用 |
| --- | --- |
| [`prepare_data.py`](prepare_data.py) | 校验图片、统一类别名、生成缩放后的训练缓存 |
| [`rice_common.py`](rice_common.py) | 模型构建、ImageNet 权重加载、checkpoint 读取 |
| [`train.py`](train.py) | 迁移学习训练与验证，按 macro-F1 保存最优权重 |
| [`evaluate.py`](evaluate.py) | 输出 accuracy、macro-F1、每类指标和混淆矩阵 |
| [`predict.py`](predict.py) | 对单张图片输出 Top-K 类别概率 |
| [`requirements.txt`](requirements.txt) | Python 依赖 |
| [`field_detection/`](field_detection/) | 田间病虫害检测：数据转换、训练、切块推理和预警 |
| [`rice_weed/README.md`](rice_weed/README.md) | 水稻与杂草分割的数据集选择和后续训练方案 |
| [`LICENSE.md`](LICENSE.md) | GNU AGPL v3.0 或更高版本许可 |
| [`NOTICE.md`](NOTICE.md) | 两个数据集的来源、CC BY 4.0 许可和第三方声明 |
| [`CONTRIBUTING.md`](CONTRIBUTING.md) | 贡献方式及贡献许可说明 |
| [`.gitignore`](.gitignore) | 排除原始数据、缓存、权重和运行产物 |
| [`results/baseline_resnet18/`](results/baseline_resnet18/) | 叶部分类 baseline 的轻量指标 |
| [`results/field_detection/`](results/field_detection/) | 田间检测器的指标和训练曲线 |
| [`docs/class_preview.jpg`](docs/class_preview.jpg) | 8 个叶部类别的样例拼图 |
| [`docs/field_detection_preview.jpg`](docs/field_detection_preview.jpg) | 田间检测样例 |

## 数据集约定

当前数据放在项目根目录的 `rice_dataset/` 下，目录结构如下。该目录已被 `.gitignore` 排除，不会提交到 GitHub；克隆仓库后把数据按同样结构放到根目录即可。

```text
rice_dataset/
├── train/
│   ├── Healthy/
│   ├── Insect/
│   ├── Leaf scald/
│   ├── rice/
│   ├── Rice Blast/
│   ├── Rice Leaffolder/
│   ├── Rice Stripes/
│   └── Rice Tungro/
└── val/
    ├── Healthy/
    ├── Insect/
    ├── Leaf Scald/
    ├── Rice/
    ├── Rice Blast/
    ├── Rice Leaffolder/
    ├── Rice Stripes/
    └── Rice Tungro/
```

当前数据检查结果：

- 共 17,138 张图片：train 14,369 张，val 2,769 张。
- 8 个类别；训练集中数量最少的是 `Rice`，只有 128 张，`Rice` 的验证集只有 16 张。
- 原始类别名在两个 split 中不一致：`Leaf scald` / `Leaf Scald`、`rice` / `Rice`。`prepare_data.py` 会自动统一为 `Leaf Scald`、`Rice`。
- 图片尺寸范围为 293×306 到 4064×4160，共 474 张 RGBA 图片；未发现无法读取的图片。
- 未发现跨 train/val 的完全重复图片；val 内部有 36 组完全重复（每组多出 1 张）。官方验证集沿用原划分，不自动去重。

> `Rice` 是数据集里的一个独立类别，数据发布方将其描述为 “General rice leaf images”；不要把它等同于 `Healthy`，也不要用它代表所有水稻。类别含义以原始数据标注为准。

## 数据来源与引用

本地 `rice_dataset/` 来自 Elsevier 旗下的 Mendeley Data 开放数据集：

> Rifat, S. H., Layes, T. A., Hasan, A., & Mojumdar, M. U. (2024). *Rice Leaf Disease and Pest Dataset Overview* (Version 1) [Data set]. Mendeley Data. https://doi.org/10.17632/vwv3nry3wr.1

相关数据论文：

> Hasan, A., Layes, T. A., Afridi, A. S., Rifat, S. H., Nur, F. N., & Moon, N. N. (2025). A comprehensive dataset of rice leaf images for disease detection using machine learning. *Data in Brief*, 62, 111977. https://doi.org/10.1016/j.dib.2025.111977

- 数据集页面：https://data.mendeley.com/datasets/vwv3nry3wr/1 ，标注许可为 **[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)**。
- Mendeley v1 记录为 2,769 张原始图片、增广后 19,128 张，类别说明中包含 `Rice: General rice leaf images`；本地验证集恰好也是 2,769 张。相关论文报告 19,000 张（2,753 张原始图 + 16,247 张增广图）且正文只列 7 类。数据集页面、论文和本地子集之间存在版本/统计差异，本项目以本地实际文件及 `manifest.csv` 为准。
- 本地为 train 14,369 + val 2,769，共 17,138 张，与发布方的 19,128 张增广总数并不一致，可能是本地取用的子集或重新划分；引用或复现实验时请注明这一点，不要声称完整复现了官方划分。
- 本仓库对数据做了类别名规范化、缩放缓存，训练阶段还会做随机数据增强；这些修改不代表原作者对本项目的背书。若公开仓库，请保留以上署名、DOI、许可链接和修改说明。

## 1. 环境

要求 Python 3.9+。已在 Python 3.9.13、PyTorch 2.5.1+cu121、NVIDIA RTX 4060 Laptop（8 GB）环境下确认依赖可用。

```bash
python -m pip install -r requirements.txt
python -c "import torch; print(torch.__version__, torch.cuda.is_available())"
```

如果没有 CUDA，可以到 [PyTorch 官网](https://pytorch.org/get-started/locally/) 选择对应的安装命令。项目默认会自动选择 CUDA，也可用 `--device cpu` 强制使用 CPU。

首次使用 `--pretrained DEFAULT` 时会自动下载 torchvision 的 ImageNet 权重，因此需要联网。离线时可以用 `--pretrained /path/to/state_dict.pth` 指定本地权重，或使用 `--pretrained none` 从随机初始化开始训练（效果通常更差，训练时间也更长）。

### 预训练权重下载失败时

如果 traceback 最后停在 `_build_backbone` / `load_state_dict_from_url`，并出现：

```text
urllib.error.URLError: <urlopen error [Errno 2] No such file or directory>
```

这通常不是模型或数据错误，而是下载 ImageNet 权重时的网络/TLS 失败。当前 `rice_common.py` 会自动改用 `requests` 重试一次。若仍然失败，可以手动下载后传给 `--pretrained`：

```bash
python -c "from torchvision.models import ResNet18_Weights; print(ResNet18_Weights.DEFAULT.url)"
# 用浏览器或 curl 下载上面打印的 .pth 文件，然后：
python train.py --data data/processed --arch resnet18 --pretrained path/to/resnet18-f37072fd.pth --run-dir runs/rice_resnet18_manual
```

### DataLoader 子进程启动失败时

如果看到 `Failed to load image Python extension: [WinError 1455]`，或子进程 traceback 中出现 `ModuleNotFoundError: No module named 'xml.etree'`，通常不是缺少依赖包，而是 Windows 内存/页面文件资源不足，导致新 worker 无法导入 PyTorch。关闭占内存的程序，或直接使用 `--workers 0`。本仓库在 Windows 上默认使用 0 个 worker。若失败后留下 `python.exe` 进程，先结束对应的 `train.py` 进程树再重试。

## 2. 生成训练缓存

原始图片最大超过 4000 像素，训练时逐个解码会明显拖慢数据加载。先统一类别名并缩放、填充到 256×256：

```bash
python prepare_data.py --source rice_dataset --out data/processed --size 256 --workers 4
```

输出：

```text
data/processed/
├── classes.json       # 类别映射、数量统计
├── manifest.csv       # 原始文件 -> 缓存文件对应关系
├── train/<class>/*.jpg
└── val/<class>/*.jpg
```

说明：

- 保留完整画面，按比例缩放后放在 256×256 的白色画布上，不直接裁切长叶片。
- RGBA 图片会合成到白色背景后再保存为 RGB JPEG。
- `data/` 同样已被 `.gitignore` 排除；缓存可随时由原始数据重新生成。
- 如果输出目录已存在，需要换一个 `--out`；传入 `--overwrite` 时旧目录会被改名为带时间戳的备份，不会直接删除。

## 3. 开始训练

```bash
python train.py --data data/processed --arch resnet18 --epochs 20 --batch-size 64 --workers 0 --run-dir runs/rice_resnet18
```

启动后会打印设备、类别、每类训练样本数和输出目录，然后按 epoch 输出。若 `runs/rice_resnet18` 已存在（例如本地已有 baseline 结果），再次训练时请改用新目录名，例如 `runs/rice_resnet18_retry`。

```text
Epoch 01/20 | train_loss 1.2345 | val_loss 0.4567 | val_acc 0.8123 | val_macro_f1 0.6543 | ...
```

默认配置：

- 模型：`resnet18`，使用 ImageNet 预训练权重（8 类时约 1118 万参数，属于较小的分类骨干）。
- 输入：224×224。
- 优化器：AdamW，余弦学习率衰减，20 个 epoch，早停耐心值 5。
- 数据增强：随机裁剪、水平/垂直翻转、±15° 旋转、轻度亮度/对比度/饱和度扰动。
- 损失：交叉熵 + 标签平滑 + 按类别频率的 `sqrt` 权重（缓解 `Rice` 等类别过少的问题）。
- 模型选择指标：验证集 macro-F1，而不是只看 accuracy。

训练产物位于 `runs/rice_resnet18/`：

```text
runs/rice_resnet18/
├── best.pt        # 当前验证集 macro-F1 最高的权重
├── history.csv    # 每个 epoch 的指标
├── args.json      # 本次训练参数
└── summary.json   # 汇总结果
```

`--run-dir` 必须为空目录，避免误覆盖之前的实验结果；不传该参数时会自动生成 `runs/<arch>_<timestamp>/`。

### 其他模型和常用参数

```bash
# 更轻量的模型
python train.py --data data/processed --arch mobilenet_v3_large --run-dir runs/rice_mbv3

# 显存不足时
python train.py --data data/processed --batch-size 32 --run-dir runs/rice_resnet18_bs32

# 机器内存较充足时（例如 >= 32 GB），可以尝试多进程加载提速
python train.py --data data/processed --workers 2 --run-dir runs/rice_resnet18_w2

# 关闭混合精度（排查数值问题时）
python train.py --data data/processed --no-amp --run-dir runs/rice_resnet18_fp32
```

可选架构：`resnet18`、`mobilenet_v3_large`、`efficientnet_b0`。

完整参数可直接查看：

```bash
python train.py --help
```

## 4. 评估

训练完成后运行：

```bash
python evaluate.py --data data/processed --weights runs/rice_resnet18/best.pt --split val
```

脚本会打印 accuracy、macro-F1、每类 precision/recall/F1/support 以及混淆矩阵，并保存到：

```text
runs/rice_resnet18/val_metrics.json
```

注意：这里的 `val` 同时用于早停和模型选择，适合作为开发阶段验证集，但不等于完全独立的最终测试集。如果后续要报告最终效果，建议固定一份不参与调参的测试数据。

## 5. 单张图片预测

```bash
python predict.py --weights runs/rice_resnet18/best.pt --image "rice_dataset/val/Rice Blast/example.jpg" --topk 3
```

把示例路径替换成实际图片即可。输出示例：

```text
Image: rice_dataset/val/Rice Blast/example.jpg
1. Rice Blast           0.9342
2. Leaf Scald           0.0311
3. Rice Tungro          0.0120
```

加 `--json` 可输出机器可读结果。`predict.py` 会直接读取原始图片，因此不需要先执行 `prepare_data.py`。

## Baseline 实测结果

本机已用真实数据完整跑通一次训练、评估和单图预测（不是合成数据烟测）：

- 环境：NVIDIA RTX 4060 Laptop 8 GB，PyTorch 2.5.1+cu121，CUDA + AMP。
- 命令：`python train.py --data data/processed --arch resnet18 --epochs 20 --batch-size 64 --workers 0 --run-dir runs/rice_resnet18`
- 计划训练 20 个 epoch；早停于第 19 个 epoch，最佳权重来自第 14 个 epoch；总耗时 2433.3 秒（约 40.6 分钟）。
- 验证集：2,769 张，**accuracy 0.9122，macro-F1 0.9172**。

| 类别 | precision | recall | F1 | support |
| --- | ---: | ---: | ---: | ---: |
| Healthy | 0.9404 | 0.9154 | 0.9277 | 603 |
| Insect | 0.9035 | 1.0000 | 0.9493 | 281 |
| Leaf Scald | 0.9526 | 0.8124 | 0.8769 | 421 |
| Rice | 0.8889 | 1.0000 | 0.9412 | 16 |
| Rice Blast | 0.9143 | 0.8894 | 0.9017 | 696 |
| Rice Leaffolder | 0.9234 | 0.9271 | 0.9253 | 247 |
| Rice Stripes | 0.8400 | 0.9474 | 0.8905 | 266 |
| Rice Tungro | 0.8736 | 0.9833 | 0.9252 | 239 |

轻量结果已归档在 [`results/baseline_resnet18/`](results/baseline_resnet18/)：`args.json`、`history.csv`、`summary.json`、`val_metrics.json`。权重通过 [GitHub Release v0.2.0](https://github.com/Einzbern220/rice-disease-classification/releases/tag/v0.2.0) 的最小推理包提供，普通 Git 历史不包含权重。该验证集同时参与早停和选模，不是独立的最终测试集。

需要注意，`Leaf Scald` 的 recall 只有 0.8124，且 `Rice` 的验证样本只有 16 张，因此这两个类别的单类指标稳定性有限；整体 accuracy 也不应脱离类别分布单独解读。

## 田间病虫害检测（第二阶段）

田间检测器使用 [Field Rice Disease and Pest Dataset](https://huggingface.co/datasets/InriaXagriscienceFM/field_rice_disease_and_pest_unlabeled) 训练，数据卡标注为 CC BY 4.0，共 9,296 张有标注田间近景图。去除 1,137 条完全重复记录、并将跨训练/验证集重复的组归入训练后，本地得到 6,710 训练 + 1,449 验证张唯一图像。

检测类别为 3 类虫害 + 3 类病害：

- 虫害：`rice_leaf_roller`（稻纵卷叶螟）、`rice_water_weevil`（稻水象甲）、`rice_leafhopper`（稻叶蝉）
- 病害：`bacterial_blight`（白叶枯病）、`brown_spot`（胡麻斑病）、`rice_blast`（稻瘟病）

YOLO11n（640×640，20 epoch）在验证集上的结果：

- mAP50：**0.9148**
- mAP50-95：**0.5369**
- precision：**0.8847**
- recall：**0.8695**

使用方式、切块推理和完整限制说明见 [`field_detection/README.md`](field_detection/README.md)。预训练权重和最小推理包在 [Release v0.2.0](https://github.com/Einzbern220/rice-disease-classification/releases/tag/v0.2.0) 的 `rice_field_detection_minimal.zip` 中。最小单图推理命令如下：

```powershell
python field_detection/predict.py --weights runs/field_detection/yolo11n_640/weights/best.pt --image "D:\田间照片.jpg" --output "D:\field_result.jpg"
```

脚本会输出标注图和 JSON：包含每个候选框、类别计数，以及“检测到疑似病虫害”的 `warning`。它不是实验室诊断，高分辨率田块图使用 640/96 切块时可能出现额外误检，需要在真实目标田块上继续验证和校准阈值。

当前检测器只覆盖上述 6 个类别，没有“水稻 vs 杂草”类别，也不能替代像素级的水稻/杂草分割；后者见 [`rice_weed/README.md`](rice_weed/README.md) 的准备方案。数据来源和许可差异见 [`NOTICE.md`](NOTICE.md)。

## 已知数据问题与后续方向

1. **类别不平衡明显**：`Rice` 训练样本仅 128 张，验证集仅 16 张，该类的 F1 波动会很大。继续提升时应优先补充该类样本。
2. **`Insect` 与 `Rice Leaffolder` 的视觉边界需要复核**：两者都与虫害相关，建议检查标注定义，避免类别语义重叠。
3. **背景差异可能影响泛化**：数据中既有白色背景样本，也有田间背景样本，实际应用时需要用外部图片验证。
4. **GitHub 仓库不含数据与权重**：数据集采用 CC BY 4.0，公开时请保留作者署名、DOI、许可链接和修改说明；原始数据体积较大，仍建议放在外部数据仓库。模型权重通常建议放到 Releases 或 Git LFS，而不是直接提交到 Git 历史。
5. 如需形成可复现实验记录，可在训练完成后把 `best.pt`、`history.csv`、`val_metrics.json` 一起归档，并在 README 中记录 commit、命令和评估结果。

## 许可

自 v0.2.0 起，本仓库的原创代码、文档和发布的模型权重采用 [GNU Affero General Public License v3.0 或更高版本](LICENSE.md)（AGPL-3.0-or-later）授权。该许可允许商业使用、修改和再分发，但分发或提供网络服务时必须遵守 AGPL 的源代码开放等条款。SPDX 标识：`AGPL-3.0-or-later`。GitHub 的自动许可证识别可能显示为 “Other”，以 [`LICENSE.md`](LICENSE.md) 正文为准。

之所以采用 AGPL，是因为田间检测模块依赖 Ultralytics YOLO（AGPL-3.0）；请同时遵守 [Ultralytics 的许可条款](https://www.ultralytics.com/license)。模型权重按 Ultralytics 的许可说明以 AGPL-3.0 分发。此前 v0.1.0 的发布物仍按各自发布时的许可条款提供。

第三方数据集及由其制作的样例图仍遵循原发布方的许可（CC BY 4.0），详见 [`NOTICE.md`](NOTICE.md)。数据集本身不在本仓库中。

## 参与贡献

欢迎通过 GitHub Issue 和 Pull Request 参与改进。贡献前请阅读 [`CONTRIBUTING.md`](CONTRIBUTING.md)。提交贡献即表示同意该贡献按本项目相同的 AGPL-3.0-or-later 许可提供。
