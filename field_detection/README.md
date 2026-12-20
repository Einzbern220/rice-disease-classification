# 水稻田病虫害检测（Field Rice Pest and Disease Detection）

> **许可：** 本目录使用 Ultralytics YOLO（AGPL-3.0），其训练产物也按 AGPL-3.0 处理。从 v0.2.0 起，本项目整体采用 **AGPL-3.0-or-later**，允许商业使用但需要遵守 AGPL 的源代码开放等条款。详见 [`LICENSING.md`](LICENSING.md) 和 [`NOTICE.md`](../NOTICE.md)。

这是继单叶图片分类之后增加的第二阶段能力：对田间拍摄的水稻叶片照片做**目标检测**，输出病虫害区域框、类别和置信度，并给出简单的检测预警。

已训练权重和最小推理包：[Release v0.2.0](https://github.com/Einzbern220/rice-disease-classification/releases/tag/v0.2.0)。

![田间检测样例](../docs/field_detection_preview.jpg)

> 当前模型检测 6 类：`rice_leaf_roller`、`rice_water_weevil`、`rice_leafhopper`、`bacterial_blight`、`brown_spot`、`rice_blast`。它不是“水稻 vs 杂草”分割模型，也不是实验室确诊系统。

## 数据来源

本阶段使用：

- Hugging Face 版本：https://huggingface.co/datasets/InriaXagriscienceFM/field_rice_disease_and_pest_unlabeled
- 原始记录：Zhu, H. (2026). *Field Rice Disease and Pest Dataset* [Dataset]. figshare. https://doi.org/10.6084/m9.figshare.33717316
- 数据论文（使用时应引用）：Zhu, H., Luo, X., Zeng, Y., Tan, W., Zeng, Q., & Qian, H. (2025). *Lightweight State-Space YOLO for Field Rice Disease and Pest Detection: Statistical Evaluation, Robustness Analysis, and Edge-NPU Deployment*. Research Square. https://doi.org/10.21203/rs.3.rs-9928737/v1

Hugging Face 数据卡标注许可为 [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)，共 9,296 张田间图像、18,182 个标注框，原始划分为 7,436 训练 / 1,860 验证（按采集 session 划分）。本地转换时移除了 1,137 条完全重复记录，并把跨划分重复的组归入训练，最终得到 6,710 训练 + 1,449 验证张唯一图像。详情见 [`NOTICE.md`](../NOTICE.md) 和数据集的原始 README。

注意：原始 Figshare 记录的页面没有单独显示 license 字段；这里采用 Hugging Face/AgML 版本数据卡声明的 CC BY 4.0。若要再分发原始图像，建议先与原作者确认原始条款。

## 安装

```powershell
python -m pip install -r field_detection/requirements.txt
```

本机已经安装 PyTorch CUDA；没有 CUDA 时也可以运行预测，但检测训练会很慢。

## 1. 下载并转换数据

原始 Parquet 文件不进入 Git。可在项目根目录用 Hugging Face 工具下载：

```powershell
python -c "from huggingface_hub import snapshot_download; snapshot_download(repo_id='InriaXagriscienceFM/field_rice_disease_and_pest_unlabeled', repo_type='dataset', local_dir='data/field_hf')"
```

下载后会得到：

```text
data/field_hf/data/train-00000-of-00002.parquet
data/field_hf/data/train-00001-of-00002.parquet
```

然后转换：

```powershell
python field_detection/prepare_data.py --source data/field_hf/data --out data/field_yolo
```

输出 `data/field_yolo/`：`images/{train,val}`、`labels/{train,val}`、`data.yaml`、`dataset_info.json`、`manifest.csv`。`data/` 和 `runs/` 已被 `.gitignore` 排除。

## 2. 训练

```powershell
python field_detection/train.py --data data/field_yolo/data.yaml --model yolo11n.pt --epochs 20 --imgsz 640 --batch 16 --workers 0 --device 0 --project runs/field_detection --name yolo11n_640
```

默认是 YOLO11n，输入 640×640，batch 16。Windows 内存紧张时保持 `--workers 0`，不要开多进程 worker。如果出现 CUDA 显存不足，先降低 `--batch`。

## 3. 单张田块图片检测和预警

```powershell
python field_detection/predict.py --weights runs/field_detection/yolo11n_640/weights/best.pt --image "D:\田块照片.jpg" --conf 0.25 --tile-size 640 --output "D:\result.jpg"
```

脚本会输出：

- 带框和类别/置信度的标注图；
- 同名 `.json`，包含每个检测框、类别计数和 `warning` 信息；
- `warning.level` 为 `attention` 表示检测到疑似病虫害，`none` 表示当前阈值下未检测到；它不是经过校准的病情严重度分级。

`--tile-size 640` 会对高分辨率大图切块检测并用 NMS 合并，适合田间整株/田块照片；设置 `--tile-size 0` 则直接对整张图推理。`--overlap 96` 控制切块重叠。

## 4. 评估

训练脚本结束时会用选出的 `best.pt` 再做一次 val 评估，结果写到 `runs/field_detection/yolo11n_640/metrics.json`。Ultralytics 还会在同一个目录下生成 `results.csv`、PR 曲线、混淆矩阵和训练曲线；轻量版本已归档到 [`results/field_detection/`](../results/field_detection/)。

当前验证集同时用于早停和选模，不是独立的最终测试集；由于数据中仍可能存在未检出的近似重复图片，验证分数应视为开发阶段指标。

## 实测结果

本机实际完成 20 个 epoch（约 0.97 小时）的 YOLO11n 训练，最佳权重在验证集上的结果：

- mAP50：**0.9148**
- mAP50-95：**0.5369**
- precision：**0.8847**
- recall：**0.8695**

各类别的 mAP50-95：`rice_leaf_roller` 0.646、`rice_water_weevil` 0.653、`rice_leafhopper` 0.605、`bacterial_blight` 0.516、`brown_spot` 0.423、`rice_blast` 0.378。详细结果见 [`results/field_detection/metrics.json`](../results/field_detection/metrics.json) 和 `results.csv`。

用 `predict.py` 在 300×300 验证图上测试成功（`bacterial_blight`，0.63）；对 1434×2048 验证图使用 640/96 切块也成功输出 3 个候选框，但其中出现额外误检，说明切块阈值需要在真实田块图上进一步校准。

## 限制

- 数据是智能手机在田间拍摄的**近景/局部叶片图**，并非航拍或大视场整田图像。模型检测的是叶片上的症状/害虫区域，不是“水稻 vs 杂草”或“健康/患病”二分类。
- 类别中没有 `Healthy` 类；没有检测框只表示“未发现模型支持的病虫害”，不代表水稻健康。
- 该模型只覆盖 6 个类别；其他病虫害、品种、地区、季节和拍摄设备可能产生漏检/误检。
- 预警只做检测触发的提示，不能替代农技人员的现场诊断，也不能直接推导具体农药或用量。
- 训练数据许可证和引用要求见 [`NOTICE.md`](../NOTICE.md)；原始数据及本地转换缓存不进入 Git。
