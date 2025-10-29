![Python 3.8](https://img.shields.io/badge/python-3.8-green.svg)

# CWFA
Global Average Feature Augmentation For Robust Semantic Segmentation With Transformers.<br>
[Alberto G. Rodriguez Salgado](https://albertorodriguez.my.canva.site), [Philipp Harzig](), [Maying Shen](), [Peter Mayer]() and [Jose M. Alvarez](https://alvarezlopezjosem.github.io/).

<div align="center">
  <a href="https://github.com/NVlabs/CWFA/"><img src="https://img.shields.io/static/v1?label=Project&message=Github&color=blue&logo=github-pages"></a> &ensp;
  <a href="https://arxiv.org/abs/2412.01941"><img src="https://img.shields.io/static/v1?label=Arxiv&message=CWFA&color=red&logo=arxiv"></a> &ensp;
</div>

<div align="center">
<img src="/assets/images/CWFA_main_figure.png" alt="Alt text" title="Optional title" style="width: 1150px;">
</div>
<p align="center">
  Figure 1: CWFA applied to an encoder-decoder architecture.
</p>

<br>


This repository contains the official Pytorch implementation of training & evaluation code and the pretrained models for [CWFA]().

We use [MMSegmentation v0.13.0](https://github.com/open-mmlab/mmsegmentation/tree/v0.13.0) as the codebase and build on top of the official [SegFormer repository](https://github.com/NVlabs/SegFormer/tree/master).

## 💡 Introduction

We introduce **CWFA**, a lightweight feature augmentation module designed to enhance the robustness of Vision Transformers for semantic segmentation tasks. CWFA improves performance on unseen natural corruptions with minimal computational overhead and no impact on clean data performance. Core designs include:

(1) **Channel-wise perturbation**: Unlike existing methods that add independent noise per feature, CWFA applies a global, channel-wise perturbation based on a normalized average feature, ensuring efficient and consistent augmentation.  
(2) **Minimal overhead**: CWFA computes perturbations using a simple global average pooling operation, adding only ~2% to training time without increasing inference costs.  
(3) **Plug-and-play**: CWFA is a model-agnostic module that can be seamlessly integrated into Vision Transformers of any size or architecture.  

As a result, CWFA achieves state-of-the-art robustness for semantic segmentation on benchmarks like **Cityscapes-C** and **ADE20K-C**, with up to **27.7% mIoU improvement** on corruptions like impulse noise and snow. For example, **CWFA-augmented SegFormer-B5** sets a new state-of-the-art **84.3% retention rate**, surpassing previous models like FAN-STL. CWFA is simple, efficient, and highly effective in ensuring robust Vision Transformers.

## Results and Pre-trained Models
### SegFormer+CWFA Cityscapes trained models

---

| Model               | Params | Cityscapes [mIoU] | Cityscapes-C [mIoU] | Cityscapes-C Retention | Download |
|:-------------------:|:------:|:-----:|:-------:|:---------:|:--------:|
| **SegFormer-B0 + CWFA** | 3.4M   | 76.4 | 57.4 | 75.1  | [Download](https://drive.google.com/file/d/1YxvH80Co_rSW13Xuat8na2Fr6uMlDRf0/view?usp=share_link) |
| **SegFormer-B1 + CWFA** | 13.1M  | 78.2  | 61.7 | 78.9  | [Download](https://drive.google.com/file/d/1lpUbM3ib7pjdVpFENGCnt59BR_bFZLhA/view?usp=share_link) |
| **SegFormer-B2 + CWFA** | 24.2M  | 81.2 | 66.7 | 82.1  | [Download](https://drive.google.com/file/d/1V17nk0IRjMHHL9B3OAsTku_KCuAoH8MJ/view?usp=share_link) |
| **SegFormer-B3 + CWFA** | 44.0M  | 81.5 | 68.2 | 83.7  | [Download](https://drive.google.com/file/d/1TWbHxejniawLpPXCiYAaX9zAHOZox_nk/view?usp=share_link) |
| **SegFormer-B4 + CWFA** | 60.8M  | 82.1  | 69.0 | 84.0  | [Download](https://drive.google.com/file/d/1hejW50UXOMxxsdIX-bARnyV9xv6iQ48d/view?usp=share_link) |
| **SegFormer-B5 + CWFA** | 81.4M  | 82.2  | 69.3 | 84.3  | [Download](https://drive.google.com/file/d/1ESTzov26hTjL1KQGbdGj5qGbvhvSeYWv/view?usp=share_link) |

---

### SegFormer+CWFA ADE20K trained models

---

| Model                   | Params | ADE20K [mIoU] | ADE20K-C [mIoU]  | ADE20K-C Retention | Download |
|:-----------------------:|:------:|:-----:|:-------:|:---------:|:--------:|
| **SegFormer-B0 + CWFA**  | 3.7M   | 36.7 | 25.3 | 69.0  | |
| **SegFormer-B1 + CWFA**  | 13.6M  | 40.3  | 29.4 | 73.0  | |
| **SegFormer-B2 + CWFA**  | 27.3M  | 45.5  | 36.0 | 79.2  | |
| **SegFormer-B3 + CWFA**  | 47.2M  | 47.3  | 38.2 | 80.9  |  |
| **SegFormer-B4 + CWFA**  | 64.0M  | 48.8  | 39.8 | 81.7  |  |
| **SegFormer-B5 + CWFA**  | 84.6M  | 49.8  | 40.5 | 81.3  | |

---

## Demo
### Semantic Segmentation on Cityscapes-C

<p align="center">
<img src="demo/Demo_CWFA_CityC.gif" alt="animated">
</p>

## Installation

For install and data preparation, please refer to the guidelines in [MMSegmentation v0.13.0](https://github.com/open-mmlab/mmsegmentation/tree/v0.13.0).

Other requirements:
```pip install timm==0.3.2```

An example (works for me): ```CUDA 10.1``` and  ```pytorch 1.7.1``` 

```
pip install torchvision==0.8.2
pip install timm==0.3.2
pip install mmcv-full==1.2.7
pip install opencv-python==4.5.1.48
pip install -e . --user

# to be able to train with corruptions (ablation studies experiment) 
pip install scikit-image 

```

 ## Install CWFA as a library 
 To install CWFA as a library from the .whl file located in the dist directory, run:
 
```
 pip install  CWFA-1.0.1-py3-none-any.whl
```

Once CWFA is installed, you can use it in your model as follows: 

```
 from CWFA  import  ChannelWiseFeatureAugmentation 
```


## Evaluation

Download `trained weights`. 
(
[google drive](https://drive.google.com/drive/folders/1aaK1EzAI7m5z9l0SluJd1fAE9mOXwsez) 
)

Example: evaluate ```SegFormer-B0``` on ```Cityscapes```:

```
# Single-gpu testing
python tools/test.py local_configs/segformer/B0/segformer.b0.1024x1024.city.160k.py /path/to/checkpoint_file
```
Example: evaluate ```SegFormer-B0``` on ```Cityscapes-C```:

```
# Single-gpu testing and save results for every corruption & severity level in csv file
python cityscapes_c_evaluation_csv.py local_configs/segformer/B0/segformer.b0.1024x1024.city.160k.py /path/to/checkpoint_file --save_name b0_city_c.csv
```

## Usage

```python
import torch
from CWFA import ChannelWiseFeatureAugmentation  # after installation

# 1) Parameter dictionary
cwfa_params = {
    "p_cwfa": 0.3,     # Probability of applying CWFA
    "eps_fixed": 9   # Constant epsilon for L2 perturbation
}

# 2) Instantiate
cwfa_augmentation = ChannelWiseFeatureAugmentation(cwfa_params)

# 3) Example tensor (N=4, C=3, H=32, W=32)
X = torch.randn(4, 3, 32, 32)

# 4) Apply CWFA
X_aug, applied = cwfa_augmentation(X)

print("Augmented shape:", X_aug.shape)  
print("CWFA applied?", applied)
```

## Parameters

- **`p_cwfa`** *(float)*  
  Probability of applying the augmentation, in the range \([0, 1]\).  
- **`eps_fixed`** *(float)*  
  A constant perturbation strength value.

## License
CWFA is released under the [MIT license](LICENSE).

## Citation
```
@inproceedings{,
  title={Global Average Feature Augmentation for Robust Semantic Segmentation with Transformers},
  author={Alberto Gonzalo Rodriguez Salgado,  Maying Shen, Philipp Harzig, Peter Mayer, Jose M. Alvarez},
  journal={arXiv preprint arXiv:2412.01941},
  year={2024}
}
```
