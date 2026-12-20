# 水稻与杂草区分（准备阶段）

目标是增加“画面中的水稻 / 杂草 / 背景”区分能力，和现有的单叶分类、田间病虫害检测两个能力分开：先做像素级分割，再在其上判断病虫害区域。

## 首选数据集：RiceSEG

- Hugging Face：https://huggingface.co/datasets/PheniX-Lab/RiceSEG
  - 数据卡标注许可：MIT
  - 需要先在 Hugging Face 页面登录并接受该数据集的访问条件（gated）。
  - 文件包含 `RiceSEG.zip`（约 232 MB）、`original.zip`（约 1.33 GB）和类别统计表。
- 论文：*Global rice multiclass segmentation dataset (RiceSEG): A comprehensive and diverse high-resolution RGB-annotated images for the development and benchmarking of rice segmentation algorithms*. Plant Phenomics (2025). https://doi.org/10.1016/j.plaphe.2025.100099
- 项目主页：http://www.global-rice.com/
- 规模与类别：3,078 张高分辨率 RGB 标注图像，6 类：background、green vegetation、senescent vegetation、panicle、weeds、duckweed。具体“green vegetation”和“weeds”的边界要在拿到数据后按标注说明复核，不能直接假设。

## 备选数据集：WeedyRice-RGBMS-DB

- 数据论文：Nguyen, V. H., Le, C.-D., & Le, P. T. (2025). A dataset of aligned RGB and multispectral UAV imagery for semantic segmentation of weedy rice. *Data in Brief*, 63, 112237. https://doi.org/10.1016/j.dib.2025.112237
- Mendeley Data：https://doi.org/10.17632/vt4s83pxx6.1
- 规模：734 组无人机 RGB + 多光谱图像（四波段），像素级二值杂草稻掩码，1280×960。
- 优点：论文说明为 CC BY 4.0；缺点是无人机视角和多光谱，不是手机近景；Mendeley API 未单列 license 字段，下载前应复核页面，原始包约 5.3 GB。

## 建议的训练路线

1. **接入数据**：先验证 RiceSEG 的实际文件结构、掩码类别 ID 和许可条款。需要用户在浏览器中完成 Hugging Face 登录并接受数据访问条件；不要把访问令牌发到聊天里。
2. **类别映射**：确认后建立 `rice / weed / background` 三类的像素掩码。RiceSEG 的 `weeds` 和 `duckweed` 是否都归入 weed，以及 `green vegetation` 是否包含杂草，必须以数据卡/论文说明和抽样可视化确认。
3. **模型**：为避免再引入额外的 AGPL 依赖，优先使用 PyTorch/TorchVision 的语义分割模型（BSD 许可）或自行实现的小型 U-Net；高分辨率图像采用切块训练，评估 mIoU、rice IoU、weed IoU。无论使用哪个框架，仓库代码和发布权重都按项目当前的 AGPL-3.0-or-later 许可提供。
4. **推理**：输出像素级颜色叠加图和三类像素占比；与病虫害检测器分开运行，后续再尝试“先水稻/杂草分割，再在叶片上检测病虫害”的组合。
5. **交付**：代码、训练配置、指标、限制说明；原始数据不进入 Git。用户完成 RiceSEG 访问授权后，再下载和训练。

## 当前状态

准备阶段，尚未下载 RiceSEG（受 gated 访问限制），尚未训练水稻/杂草分割模型。该数据集不要求也未被放入本仓库的 Git 历史。
