# Third-Party Notices

## Rice Leaf Disease and Pest Dataset Overview

The model in this project was trained on the following third-party dataset:

- Rifat, S. H., Layes, T. A., Hasan, A., & Mojumdar, M. U. (2024).
  *Rice Leaf Disease and Pest Dataset Overview* (Version 1) [Data set].
  Mendeley Data. https://doi.org/10.17632/vwv3nry3wr.1
- Dataset page: https://data.mendeley.com/datasets/vwv3nry3wr/1
- License: Creative Commons Attribution 4.0 International (CC BY 4.0),
  https://creativecommons.org/licenses/by/4.0/

Related data paper:

- Hasan, A., Layes, T. A., Afridi, A. S., Rifat, S. H., Nur, F. N., &
  Moon, N. N. (2025). A comprehensive dataset of rice leaf images for disease
  detection using machine learning. *Data in Brief*, 62, 111977.
  https://doi.org/10.1016/j.dib.2025.111977

The dataset itself is not included in this repository; it remains under the
CC BY 4.0 terms set by its authors. `docs/class_preview.jpg` is a sample collage
made from local dataset images and is likewise provided under CC BY 4.0. The
project's AGPL-3.0-or-later license does not override the dataset's license.

Changes made for this project include class-name normalization, resizing into
a local training cache, and random data augmentation during training. These
changes do not imply endorsement by the dataset authors.

## Field Rice Disease and Pest Dataset

The field detector was trained on the following third-party dataset:

- Hugging Face copy: https://huggingface.co/datasets/InriaXagriscienceFM/field_rice_disease_and_pest_unlabeled
- Dataset card license: CC BY 4.0, https://creativecommons.org/licenses/by/4.0/
- Original record: Zhu, H. (2026). *Field Rice Disease and Pest Dataset*
  [Dataset]. figshare. https://doi.org/10.6084/m9.figshare.33717316
- Required related manuscript citation:

  Zhu, H., Luo, X., Zeng, Y., Tan, W., Zeng, Q., & Qian, H. (2025).
  *Lightweight State-Space YOLO for Field Rice Disease and Pest Detection:
  Statistical Evaluation, Robustness Analysis, and Edge-NPU Deployment.*
  Research Square. https://doi.org/10.21203/rs.3.rs-9928737/v1

The original figshare record does not expose a license field on its page. This
project relies on the CC BY 4.0 declaration on the Hugging Face/AgML copy; verify
the original terms with the dataset authors before redistributing source images.

The source contains 9,296 annotated field images with 6 classes and 18,182 boxes.
For this project it was converted to YOLO format, exact duplicate images were
removed, and duplicate groups spanning train/validation were assigned to train.
The converted dataset is not redistributed in this repository.

## Ultralytics YOLO

The field detector is trained with **Ultralytics YOLO 8.4.250**, which is
licensed under **AGPL-3.0**. Ultralytics states that models produced by its
training code are also subject to AGPL-3.0. The project's AGPL-3.0-or-later
license and release of the field detector weights follow that requirement.

- https://github.com/ultralytics/ultralytics
- https://www.ultralytics.com/license
- https://www.ultralytics.com/blog/is-yolo-free-for-commercial-use

This project does not claim authorship of Ultralytics YOLO. AGPL-3.0 permits
commercial use subject to its copyleft terms.

