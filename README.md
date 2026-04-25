# CNN vs Vision Transformer – Image Classification on Small Datasets

![Python](https://img.shields.io/badge/Python-3.8%2B-blue)
![PyTorch](https://img.shields.io/badge/PyTorch-Deep%20Learning-red)
![Status](https://img.shields.io/badge/Status-Educational-orange)

## 📊 Description

Comparison of **CNN** and **Vision Transformer (ViT)** architectures on four custom datasets built from MNIST and FashionMNIST, each designed to isolate a specific architectural sensitivity. The goal is to empirically validate the findings of Lu et al. (NeurIPS 2022) on the role of inductive biases in low-data regimes.

## 🎯 Objectives

- Design controlled datasets to stress-test each architecture's weaknesses
- Implement CNN and ViT from scratch with a fair training protocol
- Analyze per-class accuracy, generalization gap, and convergence behavior
- Quantify the impact of local inductive bias vs global self-attention

## 📐 Architectures

### CNN (`SimpleCNN`)

Three convolutional blocks (Conv2d → BatchNorm → ReLU → MaxPool), with `AdaptiveAvgPool2d` on the last block to aggregate spatial information. MLP classifier with Dropout (0.3).

| Layer | Channels | Kernel |
|---|---|---|
| Block 1 | 32 | 3×3 |
| Block 2 | 64 | 3×3 |
| Block 3 | 64 | 3×3 + AdaptiveAvgPool |

**Parameters:** 60,874

### ViT (`SimpleViT`)

Patch-based tokenization followed by L Transformer blocks with Multi-Head Self-Attention (MSA):

$$\mathbf{z}^{(0)} = \left[ \mathbf{x}_{\text{cls}} \,;\, \mathbf{x}_1^{(p)} \mathbf{E} \,;\, \dots \,;\, \mathbf{x}_N^{(p)} \mathbf{E} \right] + \mathbf{E}_{\text{pos}}$$

$$\text{head}_h = \text{softmax}\!\left(\frac{\mathbf{Q}_h \mathbf{K}_h^\top}{\sqrt{d_k}}\right) \mathbf{V}_h$$

| Hyperparameter | Value |
|---|---|
| Patch size | 4×4 (28×28) / 8×8 (56×56) |
| Embedding dim | 64 |
| Depth | 4 blocks |
| Heads | 4 |

**Parameters:** 205,066

## 📊 Datasets

| Dataset | Source | Size | Classes | Sensitivity tested |
|---|---|---|---|---|
| Fashion MNIST | FashionMNIST | 28×28 | 10 | Local texture & geometry |
| Fashion Occluded | FashionMNIST | 28×28 | 10 | Spatial masking robustness |
| Twin MNIST | MNIST | 56×56 | 2 | Long-range spatial dependency |
| Fashion Permuted | FashionMNIST | 28×28 | 10 | Global structure destruction |

**Fashion Occluded:** 5 random black masks (up to 8×8 px) per image.

**Twin MNIST:** Two digits placed at opposite corners — label is *Same* or *Different*. 20,000 samples (ViT requires more data to converge).

**Fashion Permuted:** Image split into 4×4 patches, spatially shuffled with a fixed permutation (seed=123). Local textures preserved, global structure destroyed.

## 🔧 Training Protocol

Same protocol for both architectures to ensure fair comparison:

| Parameter | Value |
|---|---|
| Optimizer | AdamW |
| Learning rate | 1e-3 |
| Weight decay | 1e-4 |
| Scheduler | CosineAnnealingLR |
| Epochs | 40 |
| Batch size | 64 |
| Gradient clipping | 1.0 |
| Train/Val split | 80/20 |

Data augmentation (random flip, rotation ±10°, translation ±10%) applied to all datasets except Twin MNIST (absolute position is task-critical).

Note: ViT trained on CPU due to MPS backend incompatibilities with certain MSA operations (Apple M1).

## 📈 Results

| Dataset | CNN | ViT | Gap |
|---|---|---|---|
| Fashion MNIST | 86.3% | 78.9% | 7.4 pts |
| Fashion Occluded | 80.9% | 72.4% | 8.5 pts |
| Twin MNIST | 80.6% | 77.9% | **2.7 pts** |
| Fashion Permuted | 79.2% | 68.4% | 10.8 pts |

**Average gap: 7.35 pts in favor of CNN.**

Key observations:
- CNN converges faster on all tasks thanks to local inductive bias
- ViT generalizes better on Twin MNIST (train/val gap: 1.3% vs 7.6% for CNN)
- ViT's self-attention advantage on long-range tasks requires sufficient data (≥20,000 samples)
- Fashion Permuted: CNN resists patch shuffling (3×3 filters slide within 4×4 patches); ViT's positional embeddings conflict with shuffled content

## 📚 Requirements

```bash
pip install torch torchvision numpy matplotlib scikit-learn tqdm
```

## 🚀 Usage

```bash
# All datasets
python CNN_vs_VIT.py

# Single dataset
python CNN_vs_VIT.py --dataset twin_mnist

# Custom parameters
python CNN_vs_VIT.py --n_epochs 60 --n_samples 15000 --device cpu
```

## 📚 References

- Lu et al., *Bridging the Gap between Vision Transformers and CNNs on Small Datasets*, NeurIPS 2022
- Dosovitskiy et al., *An Image is Worth 16×16 Words*, ICLR 2021
- Krizhevsky et al., *ImageNet Classification with Deep CNNs*, NeurIPS 2012

## 👨‍💻 Author

Alexandre Ribeiro – Université Paris Cité
