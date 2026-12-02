# [GPSToken: Gaussian Parameterized Spatially-adaptive Tokenization for Image Representation and Generation](https://arxiv.org/abs/2509.01109)

<a href='https://arxiv.org/abs/2509.01109'><img src='https://img.shields.io/badge/arXiv-2509.01109-b31b1b.svg'></a>
[![License](https://img.shields.io/badge/license-Apache%202.0-blue)](LICENSE)
[![Framework](https://img.shields.io/badge/framework-PyTorch-green)](https://pytorch.org)
[![HuggingFace](https://img.shields.io/badge/HuggingFace-Model-orange)](https://huggingface.co/xtudbxk/GPSToken/tree/main)
[![paper](https://img.shields.io/badge/NIPS'25-GPSToken-b31b1b.svg)](https://neurips.cc/virtual/2025/poster/119331)


[Zhengqiang Zhang](https://scholar.google.com.hk/citations?hl=zh-CN&user=UX26wSMAAAAJ)<sup>1,2</sup> | [Rongyuan Wu](https://scholar.google.com.hk/citations?hl=zh-CN&user=A-U8zE8AAAAJ)<sup>1,2</sup> | [Lingchen Sun](https://scholar.google.com/citations?hl=zh-CN&tzom=-480&user=ZCDjTn8AAAAJ)<sup>1,2</sup> | [Lei Zhang](https://scholar.google.com.hk/citations?hl=zh-CN&user=tAK5l1IAAAAJ)<sup>1,2,+</sup>

<sup>1</sup> The Hong Kong Polytechnic University  <sup>2</sup> OPPO Research Institute <sup>+</sup> Corresponding Author

---

### :star: Update
- **2026.04.02**: We release generator inference scripts for class-conditional ImageNet sampling (see [Generator inference](#generator-inference)).
- **2025.09.28**: We release the train scripts for GPSToken (see [here](#train-scripts)).
- **2025.09.26**: We upload the poster and slides for [NIPS 2025](https://neurips.cc/virtual/2025/poster/119331).
- **2025.09.19**: GPSToken has been accepted by [NIPS 2025](https://neurips.cc/virtual/2025/poster/119331)! 🎉🎉🎉
- **2025.09.16**: Update models to [HuggingFace](https://huggingface.co/xtudbxk/GPSToken).
- **2025.09.05**: Update code for higher resolution, including GPS-tokens merging (see [here](https://github.com/xtudbxk/GPSToken/blob/main/models/gpstoken.py#L113)) for reducing boundary artifacts and resized GroupNorm layer (see [here](https://github.com/xtudbxk/GPSToken/blob/main/models/vqvae.py#L310)) for easing color shifts.
---

## 🎯 Motivation: Beyond Fixed Grids
Effective and efficient tokenization is crucial for image representation and generation. Conventional uniform 2D/1D grid tokenization lacks flexibility in handling regions with varying shapes, textures, and locations.
We propose **GPSToken**, a **G**aussian **P**arameterized **S**patially-adaptive **Token**ization framework, enabling non-uniform tokenization via parametric 2D Gaussians. Our method:
- Partitions images into complexity-balanced regions of varying shapes and positions using an entropy-driven algorithm;
- Represents each region as a 2D Gaussian (mean for position, covariance for shape) and texture features;
- Trains a transformer to optimize Gaussian parameters and texture features for content-aware adaptation;
- - Reconstructs the image via a differentiable splatting-based renderer, enabling end-to-end training.

![](figures/gpstoken.jpg)

## 🔍 Core Highlights

#### ✅ Spatially-Adaptive Representation
- Iteratively split the image into entropy-balanced regions of varying positions and shapes -- finer partitions in complex textures -- and represent each region with a 2D Gaussian (mean for position, variance for extent) and corresponding texture features.

#### ✅ Dynamic & Scalable  
Furthermore, GPSToken supports:
- **User-Controllable Adjustment**: Manually allocate more tokens to user-interest areas for finer reconstruction.  
- **Variable Token Count**: Increase or decrease token count of each image for better efficiency-fidelity balance.  
- **Scalable to Higher Resolution**: maintain comparable performance at higher resolutions without retraining.

#### ✅ Spatial-Texture Disentanglement
- Each token encodes a **disentangled** representation: Gaussian parameters for spatial geometry and a separate vector for textural features, enabling independent manipulation for downstream tasks like generation.

#### ✅ SOTA Performance
- Achieves **psnr=28.81, ssim=0.809, rFID = 0.22, FID=1.65** on image reconstruction with only **256 tokens**, outperforming prior methods.

## 🎨 GPS-Tokens:  Mathematical Form and CUDA-Based Rendering Algorithm

Each token is represented by a **bounded 2D Gaussian function** and a individual feature, encoding spatial geometry and texture separately.

#### 📐 Standard 2D Gaussian (Unnormalized)

The core form of the $i$-th Gaussian is:

![Standard 2D Gaussian](https://latex.codecogs.com/png.latex?%5Chat%7Bp%7D_i%28x%2C%20y%29%20%3D%20%5Cexp%5Cleft%28-%5Cfrac%7B1%7D%7B2%281-%5Crho_i%5E2%29%7D%20%5Cleft%28%20%5Cfrac%7B%28x-%5Cmu_%7Bx%2Ci%7D%29%5E2%7D%7B%5Csigma_%7Bx%2Ci%7D%5E2%7D%20-%20%5Cfrac%7B2%5Crho_i%28x-%5Cmu_%7Bx%2Ci%7D%29%28y-%5Cmu_%7By%2Ci%7D%29%7D%7B%5Csigma_%7Bx%2Ci%7D%5Csigma_%7By%2Ci%7D%7D%20+%20%5Cfrac%7B%28y-%5Cmu_%7By%2Ci%7D%29%5E2%7D%7B%5Csigma_%7By%2Ci%7D%5E2%7D%20%5Cright%29%5Cright%29)

- $(\mu_{x,i}, \mu_{y,i})$: center (position)
- $\sigma_{x,i}, \sigma_{y,i} > 0$: standard deviations (scale)   
- $\rho_i \in [-1, 1]$: correlation coefficient (orientation)

> This is the unnormalized density — avoids costly $Z$ computation.

#### 📏 Bounded Support for Efficiency

To focus on local regions and enable fast GPU rendering, we define the **modified splatting kernel**:

![Bounded Gaussian Kernel](https://latex.codecogs.com/png.latex?%5Cmathbf%7Bg%7D_i%28x%2C%20y%29%20%3D%20%5Cbegin%7Bcases%7D%20%5Chat%7Bp%7D_i%28x%2C%20y%29%2C%20%26%20%5Ctext%7Bif%20%7D%20%7Cx%20-%20%5Cmu_%7Bx%2Ci%7D%7C%20%5Cleq%20s%5Csigma_%7Bx%2Ci%7D%20%5Ctext%7B%20and%20%7D%20%7Cy%20-%20%5Cmu_%7By%2Ci%7D%7C%20%5Cleq%20s%5Csigma_%7By%2Ci%7D%20%5C%5C%200%2C%20%26%20%5Ctext%7Botherwise%7D%20%5Cend%7Bcases%7D)

- $s$: spatial support factor (empirically set to $s=5$) 
  → Covers >99.999% of Gaussian mass, negligible truncation error.  

#### 🧩 Token Representation

An image is encoded as $l$ GPS-tokens: $\mathbf{z} = \{\mathbf{z}_1, \dots, \mathbf{z}_l\}$,  where each $\mathbf{z}_i = \\{\mathbf{g}_i, \mathbf{f}_i\\}$ contains:

| Component     | Symbol & Type                     | Role                          |
|---------------|-----------------------------------|-------------------------------|
| **Geometry**  | $\mathbf{g}_i = (\mu_x, \mu_y, \sigma_x, \sigma_y, \rho)$ | Spatial layout (2D Gaussian params)  |
| **Texture**   | $\mathbf{f}_i \in \mathbb{R}^{c-5}$ | Visual features (from CNN/Transformer) |

**Disentangled design**: geometry and texture can be manipulated independently.  


#### ⚡ CUDA-Based Rendering Algorithm
We implement a **CUDA-accelerated rendering algorithm** to parallelize the forward and backward processes of the bounded Gaussian splatting kernel. Implementation details are provided in the `gscuda` folder.

## 🏗️ Framework: From Image to GPS-Tokens

GPSToken pipeline: **Initialization → Refinement → Rendering → Reconstruction**
<img src="figures/framework.jpg" width="90%">

#### Spatially-adaptive Token Initialization
We use an iterative algorithm to partition the image into regions based on texture complexity. Each region's location and size initialize the Gaussian parameters of corresponding GPS-tokens, enabling a coarse spatially-adaptive representation.

#### Spatially-adaptive Token Refinement
After obtaining the initialized Gaussian parameters, we employ a transformer-based encoder to refine these parameters to achieve fine-grained spatial adaptation, while simultaneously extracting the corresponding texture features $\mathbf{f}$ for each region using RoIAlign layers. After encoder refinement, the parameters better match local textures.

#### End-to-end Reconstruction
During decoding, we first render the GPSTokens into a 2D feature map, then decode them into the reconstructed image. Following existing works, we use a combination of reconstruction loss $L_{\text{rec}}$, perceptual loss $L_{\text{perc}}$, and adversarial loss $L_{\text{adv}}$ during training.


## 📊 Experimental Results

#### 1. Image Reconstruction ($256\times 256$ on Imagenet val set)

GPSToken outperforms fixed-grid methods with same token count.

| Method           | Token Count | Params (M) | PSNR  | SSIM   | LPIPS  | rFID  | FID   |
|------------------|-------------|-----------|-------|--------|--------|-------|-------|
| SDXL-VAE         | 32x32       | 83.6      | 25.55 | 0.727  | 0.066  | 0.73  | 2.35  |
| VAVAE            | 16x16       | 69.8      | 25.76 | 0.742  | 0.050  | 0.27  | 1.74  |
| DCAE             | 8x8         | 323.4     | 23.62 | 0.644  | 0.092  | 0.98  | 2.59  |
| TiTok-B64        | 64          | 204.8     | 17.01 | 0.390  | 0.263  | 1.75  | 2.50  |
| TiTok-S128       | 128         | 83.7      | 17.66 | 0.413  | 0.220  | 1.73  | 3.25  |
| MAETok           | 128         | 173.9     | 23.25 | 0.626  | 0.096  | 0.65  | 2.01  |
| FlexTok          | 256         | 949.7     | 17.69 | 0.475  | 0.257  | 4.02  | 4.88  |
| **GPSToken-S64** | 64          | 127.5     | 22.18 | 0.578  | 0.111  | 1.31  | 3.02  |
| **GPSToken-M128**| 128         | 127.8     | 24.06 | 0.657  | 0.080  | 0.65  | 2.18  |
| **GPSToken-L256**| 256         | 128.7     | 28.81 | 0.809  | 0.043  | 0.22  | 1.65  |

#### 2. Spatial-Adaptivity Visualization
Gaussian tokens automatically concentrate on high-complexity regions.
<img src="figures/appendix_reconv_gs.jpg" width="80%">
> *from left to right*: visualization of intialized GS params, visualization of refined GS params, reconstructed imgs, GT imgs.

#### 3. User-Controllable Adaptivity
We can manually guide tokens to focus on user interest regions.
![](figures/further_application.jpg)
> *from left to right*: input img, visualization of initialized GS params, reconstructed img, visualization of adjusted GS params, reconstructed img using adjusted GS params.

#### 4. Variable Token Count of GPS-Tokens
We can **increase** or **decrease** the count of tokens for encode one image.
![](figures/further_application2.jpg)
> We use GPSToken-M128, which is trained only under 128 tokens, for demonstration.

#### 5. Scales to Higher Resolutions
GPSToken can generalize to higher resolution, e.g., $512\times 512$ or $1024\times 1024$, with models trained only on $256\times 256$.

| Method           | Tokens     | PSNR ↑ | SSIM ↑ | LPIPS ↓ | rFID ↓ | rec. sFID ↓ |
|------------------|------------|--------|--------|---------|------------|-------------|
| **512×512**      |            |        |        |         |            |             |
| SDXL-VAE  | 64×64      | 28.42  | 0.817  | 0.059   | 0.271      | 1.36        |
| VQVAE-f16| 32×32      | 21.83  | 0.604  | 0.172   | 2.29       | 7.95        |
| GPSToken-M128    | 512        | 26.74  | 0.764  | 0.073   | 0.367      | 1.93        |
| GPSToken-L256    | 1024       | 32.00  | 0.887  | 0.039   | 0.175      | 0.699       |
| **1024×1024**    |            |        |        |         |            |             |
| SDXL-VAE   | 128×128    | 33.27  | 0.909  | 0.057   | 0.113      | 0.561       |
| VQVAE-f16 | 64×64      | 25.41  | 0.744  | 0.169   | 1.40       | 4.98        |
| GPSToken-M128    | 2048       | 31.22  | 0.873  | 0.072   | 0.236      | 1.24        |
| GPSToken-L256    | 4096       | 37.71  | 0.955  | 0.031   | 0.055      | 0.276       |

## 🚀 Quick Start
#### Model Zoo

|Models|Token Count|Download|
|---|---|---|
|GPSToken-S64|64|[baidupan](https://pan.baidu.com/s/1VNc6fMXfMyinXoJR5HQM1w?pwd=82ks)/[onedrive](https://connectpolyu-my.sharepoint.com/:u:/g/personal/22040257r_connect_polyu_hk/EQd2fW0gwaJHjomCUyqISUYBcpLXOcsZ0uIMBYilSy8Wjg?e=4XDGCy)|
|GPSToken-M128|128|[baidupan](https://pan.baidu.com/s/1JoNXRU1tbHKTAocZaIPjQA?pwd=3qqt)/[onedrive](https://connectpolyu-my.sharepoint.com/:u:/g/personal/22040257r_connect_polyu_hk/EYPQ74QZiiVEuKoVlfImoOoBbyLeb-j-M50K2__S5bOXnw?e=fi1oaQ)|
|GPSToken-L256|256|[baidupan](https://pan.baidu.com/s/1iJA_YnOFS6YDgzksbPlFFg?pwd=gfuz)/[onedrive](https://connectpolyu-my.sharepoint.com/:u:/g/personal/22040257r_connect_polyu_hk/Eeu0IQCtQ8JKmKI7pqBTsB0BGpvEZZT2QftHyCowWeyasg?e=7Zlyye)|
|SiT generator (ImageNet 256, paired with GPSToken-M128)|128|[HuggingFace](https://huggingface.co/xtudbxk/GPSToken) |

One can also download the models in [HuggingFace](https://huggingface.co/xtudbxk/GPSToken).

#### Inference scripts
```
python3 inference_gsptoken.py --model_path [model_path] --data_path [data_path] --config configs/gpstoken_l256.yaml --data_size 256 --output [xxx]
```

#### Generator inference
Class-conditional image generation uses a SiT backbone on the GPS-token latent, the pretrained GPSToken decoder (e.g. M128), and per-class initial Gaussian statistics in `initg.pickle`. Place checkpoints under `weights/` (or pass absolute paths), then run:
```
bash scripts/generate.sh
```
which wraps `accelerate launch` on `inference_generator.py` with `configs/gpstoken_generator.yaml`. Main flags (override as needed):
```
python3 -m accelerate.commands.launch inference_generator.py \
  --config configs/gpstoken_generator.yaml \
  --model_path weights/generator.safetensors \
  --gpstoken_path weights/gpstoken_m128.safetensors \
  --initg_path weights/initg.pickle \
  --output [output_dir] \
  --data_count [images_per_class] --class_count 1000 \
  --cfg_scale [float] --guidance_low [0-1000] --guidance_high 1000 \
  --max_count [total_images_or_-1_for_all] \
  --batch_size 8 --steps 250 --gpus 0
```
Use `--ode` for ODE sampling (default is SDE). Outputs are PNGs named by global index under `--output`. Use a **GPSToken-M128** checkpoint from the table above for `--gpstoken_path`. Dedicated download links for the SiT generator weights and `initg.pickle` are in the extra [Model Zoo](#model-zoo) row (to be released).

#### Train scripts
- Install requirements by `pip3 -r requirements.txt`
- Download models for [perceputal](https://huggingface.co/zgcr654321/pretrained_models/blob/main/inception_v3_pytorch_weights/pt_inception-2015-12-05-6726825d.pth) and [lpips](https://huggingface.co/Raid41/ajoo/blob/1b58508e40d6f99b8f98f9ea5bdca5fb678822eb/model/vgg16-397923af.pth) loss. Then, put them at `$HOME/.cache/torch/hub/checkpoints`
- Train the model via: 
```
python3 train.py --project [name_of_project] --config configs/gpstoken_l256.yaml
```

## CITATION

```
@inproceedings{NEURIPS2025_10831838,
 author = {ZHANG, Zhengqiang and Wu, Rongyuan and Sun, Lingchen and Zhang, Lei},
 booktitle = {Advances in Neural Information Processing Systems},
 doi = {10.52202/085713-0375},
 editor = {D. Belgrave and C. Zhang and H. Lin and R. Pascanu and P. Koniusz and M. Ghassemi and N. Chen},
 pages = {11218--11249},
 publisher = {Curran Associates, Inc.},
 title = {GPSToken: Gaussian Parameterized Spatially-adaptive Tokenization for Image Representation and Generation},
 url = {https://proceedings.neurips.cc/paper_files/paper/2025/file/10831838f1cdd8fcba90188e88e7a121-Paper-Conference.pdf},
 volume = {38, Main Conference},
 year = {2025}
}
```

## CONTACT

Please leave a issue or contact zhengqiang with [zhengqiang.zhang@connect.polyu.hk](mailto:zhengqiang.zhang@connect.polyu.hk)

![visitors](https://visitor-badge.laobi.icu/badge?page_id=xtudbxk.GPSToken)
