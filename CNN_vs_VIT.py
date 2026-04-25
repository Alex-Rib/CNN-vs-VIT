import argparse
import os
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.utils.data import TensorDataset, DataLoader, random_split
from torchvision import datasets
import torchvision.transforms as T
from tqdm import tqdm
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.metrics import confusion_matrix, classification_report


###################################################################
# DATASETS
###################################################################

def _load_dataset(cls, data_dir="./data"):
    ds = cls(data_dir, train=True, download=True)
    images = ds.data.numpy().astype(np.float32) / 255.0
    labels = ds.targets.numpy()
    return images, labels

# dataset de base  FASHION MNIST
def make_fashion_mnist(n_samples=5000, data_dir="./data", img_size=28):
    images, labels = _load_dataset(datasets.FashionMNIST, data_dir)
    idx = np.random.choice(len(images), min(n_samples, len(images)), replace=False)
    return images[idx], labels[idx]

# dataset avec occlusion random (patchs noirs)
def make_fashion_occluded(n_samples=5000, data_dir="./data",
                          n_occlusions=5, occ_size=8, img_size=28):
    images, labels = _load_dataset(datasets.FashionMNIST, data_dir)
    idx = np.random.choice(len(images), min(n_samples, len(images)), replace=False)
    images, labels = images[idx].copy(), labels[idx]
    for i in range(len(images)):
        for _ in range(n_occlusions):
            r = np.random.randint(0, img_size - occ_size + 1)
            c = np.random.randint(0, img_size - occ_size + 1)
            h = np.random.randint(occ_size // 2, occ_size + 1)
            w = np.random.randint(occ_size // 2, occ_size + 1)
            images[i, r:r + h, c:c + w] = 0.0
    return images, labels

# dataset de paires MNIST (deux chiffres) avec label different 
def make_twin_mnist(n_samples=5000, data_dir="./data", img_size=56):
    mnist_images, mnist_labels = _load_dataset(datasets.MNIST, data_dir)
    digit_size = 28
    images, labels = [], []
    n_same = n_samples // 2
    n_diff = n_samples - n_same

    for k in range(n_samples):
        img = np.zeros((img_size, img_size), dtype=np.float32)
        if k < n_same:
            # same
            cls = np.random.randint(10)
            pool = np.where(mnist_labels == cls)[0]
            i1, i2 = np.random.choice(pool, 2, replace=False)
            same = 1
        else:
            # different
            c1, c2 = np.random.choice(10, 2, replace=False)
            i1 = np.random.choice(np.where(mnist_labels == c1)[0])
            i2 = np.random.choice(np.where(mnist_labels == c2)[0])
            same = 0

        img[0:digit_size, 0:digit_size] = mnist_images[i1]
        img[img_size - digit_size:img_size,
            img_size - digit_size:img_size] = mnist_images[i2]
        images.append(img)
        labels.append(same)

    # Shuffle pour éviter tout ordre dans les données
    order = np.random.permutation(n_samples)
    return np.array(images)[order], np.array(labels)[order]

# dataset avec permutation des patchs de fashionmnist 
def make_fashion_permuted_patches(n_samples=5000, data_dir="./data", img_size=28):
    images, labels = _load_dataset(datasets.FashionMNIST, data_dir)
    idx = np.random.choice(len(images), min(n_samples, len(images)), replace=False)
    images, labels = images[idx].copy(), labels[idx]

    patch_size = 4
    n_patches_per_side = img_size // patch_size  # 7
    n_patches = n_patches_per_side ** 2          # 49

    rng = np.random.RandomState(123)
    perm = rng.permutation(n_patches)

    permuted_images = np.zeros_like(images)
    for i in range(len(images)):
        patches = []
        for pr in range(n_patches_per_side):
            for pc in range(n_patches_per_side):
                patch = images[i, pr*patch_size:(pr+1)*patch_size,
                               pc*patch_size:(pc+1)*patch_size]
                patches.append(patch)

        for new_idx, old_idx in enumerate(perm):
            pr_new = new_idx // n_patches_per_side
            pc_new = new_idx % n_patches_per_side
            permuted_images[i, pr_new*patch_size:(pr_new+1)*patch_size,
                            pc_new*patch_size:(pc_new+1)*patch_size] = patches[old_idx]

    return permuted_images, labels

# config pour les datasets 
DATASET_INFO = {
    "fashion_mnist": {
        "generator": make_fashion_mnist,
        "class_names": ["T-shirt/top", "Trouser", "Pullover", "Dress", "Coat",
                        "Sandal", "Shirt", "Sneaker", "Bag", "Ankle boot"],
        "img_size": 28,
    },
    "fashion_occluded": {
        "generator": make_fashion_occluded,
        "class_names": ["T-shirt/top", "Trouser", "Pullover", "Dress", "Coat",
                        "Sandal", "Shirt", "Sneaker", "Bag", "Ankle boot"],
        "img_size": 28,
    },
    "twin_mnist": {
        "generator": make_twin_mnist,
        "class_names": ["Different", "Same"],
        "img_size": 56,
    },
    "fashion_permuted_patches": {
        "generator": make_fashion_permuted_patches,
        "class_names": ["T-shirt/top", "Trouser", "Pullover", "Dress", "Coat",
                        "Sandal", "Shirt", "Sneaker", "Bag", "Ankle boot"],
        "img_size": 28,
    },
}

# pour charger les data et créer les dataloaders 
def get_dataloaders(name, n_samples=5000, batch_size=64,
                    val_ratio=0.2, data_dir="./data"):
    if name not in DATASET_INFO:
        raise ValueError(f"Dataset inconnu : {name}. Choix : {list(DATASET_INFO.keys())}")
    info = DATASET_INFO[name]
    images, labels = info["generator"](n_samples=n_samples, data_dir=data_dir,
                                       img_size=info["img_size"])
    images_t = torch.FloatTensor(images).unsqueeze(1)
    labels_t = torch.LongTensor(labels)
    dataset = TensorDataset(images_t, labels_t)
    n_val = int(len(dataset) * val_ratio)
    n_train = len(dataset) - n_val
    train_ds, val_ds = random_split(dataset, [n_train, n_val],
                                    generator=torch.Generator().manual_seed(42))
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, drop_last=True)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False)
    return train_loader, val_loader

 # pour visualiser les datasets 
def visualize_dataset_samples(name, images=None, labels=None,
                              data_dir="./data", n_show=8, save_path=None):
    info = DATASET_INFO[name]
    if images is None or labels is None:
        images, labels = info["generator"](n_samples=2000, data_dir=data_dir,
                                           img_size=info["img_size"])
    class_names = info["class_names"]
    n_classes = len(class_names)
    fig, axes = plt.subplots(n_classes, n_show, figsize=(n_show * 1.5, n_classes * 1.5))
    if n_classes == 1:
        axes = axes[np.newaxis, :]
    for cls in range(n_classes):
        cls_imgs = images[labels == cls]
        for j in range(min(n_show, len(cls_imgs))):
            ax = axes[cls, j]
            ax.imshow(cls_imgs[j], cmap="gray", vmin=0, vmax=1)
            ax.axis("off")
            if j == 0:
                ax.set_ylabel(class_names[cls], fontsize=8, rotation=0,
                              labelpad=55, va="center")
    fig.suptitle(f"Dataset : {name}", fontsize=14, fontweight="bold")
    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()


##########################################################################
# CNN
##########################################################################

class SimpleCNN(nn.Module):
    def __init__(self, n_classes=10, hidden_dim=64):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(1, 32, 3, padding=1), nn.BatchNorm2d(32),
            nn.ReLU(True), nn.MaxPool2d(2),
            nn.Conv2d(32, 64, 3, padding=1), nn.BatchNorm2d(64),
            nn.ReLU(True), nn.MaxPool2d(2),
            nn.Conv2d(64, hidden_dim, 3, padding=1), nn.BatchNorm2d(hidden_dim),
            nn.ReLU(True), nn.AdaptiveAvgPool2d(1),
        )
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(hidden_dim, hidden_dim), nn.ReLU(True),
            nn.Dropout(0.3), nn.Linear(hidden_dim, n_classes),
        )

    def forward(self, x):
        return self.classifier(self.features(x))


######################################################################
# VISION TRANSFORMER
#######################################################################

class PatchEmbedding(nn.Module):
    def __init__(self, img_size=28, patch_size=4, in_channels=1, embed_dim=64):
        super().__init__()
        self.n_patches = (img_size // patch_size) ** 2
        self.proj = nn.Conv2d(in_channels, embed_dim,
                              kernel_size=patch_size, stride=patch_size)

    def forward(self, x):
        return self.proj(x).flatten(2).transpose(1, 2)


class TransformerBlock(nn.Module):
    def __init__(self, embed_dim=64, n_heads=4, mlp_ratio=4.0, dropout=0.1):
        super().__init__()
        self.n_heads = n_heads
        self.head_dim = embed_dim // n_heads
        self.norm1 = nn.LayerNorm(embed_dim)
        self.qkv = nn.Linear(embed_dim, embed_dim * 3)
        self.proj = nn.Linear(embed_dim, embed_dim)
        self.attn_drop = dropout
        self.norm2 = nn.LayerNorm(embed_dim)
        mlp_hidden = int(embed_dim * mlp_ratio)
        self.mlp = nn.Sequential(
            nn.Linear(embed_dim, mlp_hidden), nn.GELU(), nn.Dropout(dropout),
            nn.Linear(mlp_hidden, embed_dim), nn.Dropout(dropout),
        )

    def forward(self, x):
        B, N, C = x.shape
        x_n = self.norm1(x)

        qkv = self.qkv(x_n).reshape(B, N, 3, self.n_heads, self.head_dim).permute(2, 0, 3, 1, 4)
        q, k, v = qkv.unbind(0)

        attn_scores = (q @ k.transpose(-2, -1)) / (self.head_dim ** 0.5)
        attn_weights = F.softmax(attn_scores, dim=-1)
        attn_weights = F.dropout(attn_weights, p=self.attn_drop, training=self.training)

        attn_out = (attn_weights @ v).transpose(1, 2).contiguous().reshape(B, N, C)

        x = x + self.proj(attn_out)
        x = x + self.mlp(self.norm2(x))
        return x


class SimpleViT(nn.Module):
    def __init__(self, img_size=28, patch_size=4, in_channels=1, n_classes=10,
                 embed_dim=64, depth=4, n_heads=4, mlp_ratio=4.0, dropout=0.1):
        super().__init__()
        self.patch_embed = PatchEmbedding(img_size, patch_size, in_channels, embed_dim)
        n_patches = self.patch_embed.n_patches
        self.cls_token = nn.Parameter(torch.zeros(1, 1, embed_dim))
        self.pos_embed = nn.Parameter(torch.zeros(1, n_patches + 1, embed_dim))
        nn.init.trunc_normal_(self.cls_token, std=0.02)
        nn.init.trunc_normal_(self.pos_embed, std=0.02)
        self.dropout = nn.Dropout(dropout)
        self.blocks = nn.Sequential(*[
            TransformerBlock(embed_dim, n_heads, mlp_ratio, dropout) for _ in range(depth)
        ])
        self.norm = nn.LayerNorm(embed_dim)
        self.head = nn.Linear(embed_dim, n_classes)

    def forward(self, x):
        B = x.size(0)
        x = self.patch_embed(x)
        x = torch.cat([self.cls_token.expand(B, -1, -1), x], dim=1)
        x = self.dropout(x + self.pos_embed)
        x = self.norm(self.blocks(x))
        return self.head(x[:, 0])


######################################################################
# DATA AUGMENTATION
#######################################################################

train_augment = T.Compose([
    T.RandomHorizontalFlip(),
    T.RandomRotation(10),
    T.RandomAffine(degrees=0, translate=(0.1, 0.1)),
])


######################################################################
# TRAINING & EVALUATION
#######################################################################

def count_parameters(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def train_epoch(model, loader, optimizer, criterion, device, augment=True):
    model.train()
    tot_loss, correct, total = 0, 0, 0
    for imgs, labs in loader:
        if augment:
            imgs = train_augment(imgs)
        imgs, labs = imgs.to(device), labs.to(device)
        optimizer.zero_grad()
        logits = model(imgs)
        loss = criterion(logits, labs)
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        tot_loss += loss.item() * labs.size(0)
        correct += (logits.argmax(1) == labs).sum().item()
        total += labs.size(0)
    return tot_loss / total, correct / total


@torch.no_grad()
def evaluate(model, loader, criterion, device):
    model.eval()
    tot_loss, correct, total = 0, 0, 0
    all_p, all_l = [], []
    for imgs, labs in loader:
        imgs, labs = imgs.to(device), labs.to(device)
        logits = model(imgs)
        loss = criterion(logits, labs)
        tot_loss += loss.item() * labs.size(0)
        preds = logits.argmax(1)
        correct += (preds == labs).sum().item()
        total += labs.size(0)
        all_p.extend(preds.cpu().numpy())
        all_l.extend(labs.cpu().numpy())
    return tot_loss / total, correct / total, np.array(all_p), np.array(all_l)


def train(model, train_loader, val_loader, n_epochs=30, lr=1e-3,
          weight_decay=1e-4, device="cpu", verbose=True, augment=True):
    model = model.to(device)
    optimizer = optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    criterion = nn.CrossEntropyLoss()
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=n_epochs, eta_min=1e-6)
    history = {"train_loss": [], "val_loss": [], "train_acc": [], "val_acc": []}

    it = tqdm(range(n_epochs), desc=f"Training {model.__class__.__name__}") if verbose else range(n_epochs)
    for epoch in it:
        tl, ta = train_epoch(model, train_loader, optimizer, criterion, device, augment=augment)
        vl, va, _, _ = evaluate(model, val_loader, criterion, device)
        scheduler.step()
        history["train_loss"].append(tl)
        history["val_loss"].append(vl)
        history["train_acc"].append(ta)
        history["val_acc"].append(va)
        if verbose and (epoch + 1) % 10 == 0:
            tqdm.write(f"  Epoch {epoch+1}/{n_epochs} | "
                       f"Train: loss={tl:.4f} acc={ta:.3f} | "
                       f"Val: loss={vl:.4f} acc={va:.3f}")

    return history


#############################################################################
# PLOTTING & METRICS
#############################################################################

def plot_training_curves(cnn_h, vit_h, ds_name, save_path=None):
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    for ax, key, ylabel in [(axes[0], "loss", "Cross-Entropy"), (axes[1], "acc", "Accuracy")]:
        ax.plot(cnn_h[f"train_{key}"], label="CNN train", color="coral", lw=1.5)
        ax.plot(cnn_h[f"val_{key}"], label="CNN val", color="coral", lw=1.5, ls="--")
        ax.plot(vit_h[f"train_{key}"], label="ViT train", color="seagreen", lw=1.5)
        ax.plot(vit_h[f"val_{key}"], label="ViT val", color="seagreen", lw=1.5, ls="--")
        ax.set_title(key.capitalize(), fontsize=13)
        ax.set_xlabel("Epoch"); ax.set_ylabel(ylabel)
        ax.legend(); ax.grid(True, alpha=0.3)
        if "acc" in key:
            ax.set_ylim(0, 1.05)
    fig.suptitle(f"Courbes d'entraînement - {ds_name}", fontsize=14, y=1.02)
    plt.tight_layout()
    if save_path: plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()


def plot_confusion_matrices(cp, cl, vp, vl, class_names, ds_name, save_path=None):
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    for ax, (p, l, mn) in zip(axes, [(cp, cl, "CNN"), (vp, vl, "ViT")]):
        cm = confusion_matrix(l, p)
        cm_n = cm.astype(float) / cm.sum(axis=1, keepdims=True)
        ax.imshow(cm_n, cmap="Blues", vmin=0, vmax=1)
        ax.set_title(mn, fontsize=13, fontweight="bold")
        ax.set_xticks(range(len(class_names)))
        ax.set_yticks(range(len(class_names)))
        ax.set_xticklabels(class_names, rotation=45, ha="right", fontsize=7)
        ax.set_yticklabels(class_names, fontsize=7)
        ax.set_xlabel("Prédit"); ax.set_ylabel("Réel")
        for i in range(len(class_names)):
            for j in range(len(class_names)):
                c = "white" if cm_n[i, j] > 0.5 else "black"
                ax.text(j, i, f"{cm_n[i, j]:.2f}", ha="center", va="center", color=c, fontsize=7)
    fig.suptitle(f"Matrices de confusion - {ds_name}", fontsize=14, y=1.02)
    plt.tight_layout()
    if save_path: plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()


def plot_per_class_accuracy(cp, cl, vp, vl, class_names, ds_name, save_path=None):
    nc = len(class_names)
    ca = [(cp[cl == c] == c).mean() if (cl == c).sum() > 0 else 0 for c in range(nc)]
    va = [(vp[vl == c] == c).mean() if (vl == c).sum() > 0 else 0 for c in range(nc)]
    x = np.arange(nc); w = 0.35
    fig, ax = plt.subplots(figsize=(max(8, nc), 5))
    b1 = ax.bar(x - w/2, ca, w, label="CNN", color="coral")
    b2 = ax.bar(x + w/2, va, w, label="ViT", color="seagreen")
    ax.set_ylabel("Accuracy"); ax.set_title(f"Accuracy par classe - {ds_name}", fontsize=13)
    ax.set_xticks(x); ax.set_xticklabels(class_names, rotation=30, ha="right", fontsize=8)
    ax.legend(); ax.set_ylim(0, 1.15); ax.grid(True, alpha=0.3, axis="y")
    for b in [b1, b2]:
        for bar in b:
            h = bar.get_height()
            ax.text(bar.get_x() + bar.get_width()/2, h+0.02, f"{h:.2f}", ha="center", fontsize=7)
    plt.tight_layout()
    if save_path: plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()


def print_metrics_table(results):
    for ds, m in results.items():
        print(f"\nRésultats : {ds}")
        for k in m["CNN"]:
            print(f"  {k:<15} CNN: {m['CNN'][k]} | ViT: {m['ViT'][k]}")


##############################################################################
# MAIN
###############################################################################

def parse_args():
    p = argparse.ArgumentParser(description="CNN vs ViT")
    p.add_argument("--dataset", default="all", choices=["all"] + list(DATASET_INFO.keys()))
    p.add_argument("--n_samples", type=int, default=10000)
    p.add_argument("--batch_size", type=int, default=64)
    p.add_argument("--n_epochs", type=int, default=40)
    p.add_argument("--device", default="auto")
    p.add_argument("--output_dir", default="./results")
    p.add_argument("--data_dir", default="./data")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--hidden_dim", type=int, default=64)
    p.add_argument("--vit_depth", type=int, default=4)
    p.add_argument("--vit_heads", type=int, default=4)
    p.add_argument("--lr", type=float, default=1e-3)
    return p.parse_args()


def main():
    args = parse_args()
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)
    if torch.backends.mps.is_available():
        torch.mps.manual_seed(args.seed)

    if args.device == "auto":
        if torch.backends.mps.is_available():
            device = torch.device("mps")
        elif torch.cuda.is_available():
            device = torch.device("cuda")
        else:
            device = torch.device("cpu")
    else:
        device = torch.device(args.device)

    os.makedirs(args.output_dir, exist_ok=True)

    print(f"Device : {device} | epochs : {args.n_epochs} | Samples : {args.n_samples}")

    ds_names = list(DATASET_INFO.keys()) if args.dataset == "all" else [args.dataset]
    all_results = {}

    for ds_name in ds_names:
        info = DATASET_INFO[ds_name]
        img_size = info["img_size"]
        class_names = info["class_names"]
        n_classes = len(class_names)
        patch_size = 4 if img_size == 28 else 8

        print(f"\n{'*'*60}")
        print(f"  DATASET : {ds_name}  ({img_size} x {img_size}, {n_classes} classes)")
        print(f"{'*'*60}")

        n_samples = 20000 if ds_name == "twin_mnist" else args.n_samples

        train_ld, val_ld = get_dataloaders(ds_name, n_samples=n_samples,batch_size=args.batch_size, data_dir=args.data_dir)
        print(f"  Train: {len(train_ld.dataset)} | Val: {len(val_ld.dataset)}")

        criterion = nn.CrossEntropyLoss()
        use_augment = (ds_name != "twin_mnist")

        print(f"\n  TRAIN CNN")
        cnn = SimpleCNN(n_classes=n_classes, hidden_dim=args.hidden_dim)
        print(f"  Parametres CNN : {count_parameters(cnn):,}")
        cnn_history = train(cnn, train_ld, val_ld, n_epochs=args.n_epochs, lr=args.lr, device=device, augment=use_augment)
        _, cnn_acc, cnn_p, cnn_l = evaluate(cnn, val_ld, criterion, device)
        print(f"  CNN - Val acc: {cnn_acc:.4f}")

        vit_device = torch.device("cpu") if device.type == "mps" else device
        print(f"\n  TRAIN ViT (device: {vit_device})")
        vit = SimpleViT(img_size=img_size, patch_size=patch_size, n_classes=n_classes,
                        embed_dim=args.hidden_dim, depth=args.vit_depth, n_heads=args.vit_heads)
        print(f"  Parametres ViT : {count_parameters(vit):,}")
        vit_history = train(vit, train_ld, val_ld, n_epochs=args.n_epochs,
                            lr=args.lr, device=vit_device, augment=use_augment)
        _, vit_acc, vit_p, vit_l = evaluate(vit, val_ld, criterion, vit_device)
        print(f"  ViT - Val acc: {vit_acc:.4f}")

        # pour visualiser les graphiques décommenter : 

        # visualize_dataset_samples(ds_name, data_dir=args.data_dir,save_path=os.path.join(args.output_dir, f"{ds_name}_samples.png"))
        # plot_training_curves(cnn_history, vit_history, ds_name,
        #     save_path=os.path.join(args.output_dir, f"{ds_name}_training.png"))
        # plot_confusion_matrices(cnn_p, cnn_l, vit_p, vit_l, class_names, ds_name,
        #     save_path=os.path.join(args.output_dir, f"{ds_name}_confusion.png"))
        # plot_per_class_accuracy(cnn_p, cnn_l, vit_p, vit_l, class_names, ds_name,
        #     save_path=os.path.join(args.output_dir, f"{ds_name}_per_class.png"))

        all_results[ds_name] = {
            "CNN": {"val_accuracy": round(cnn_acc, 4),
                    "n_parametres": count_parameters(cnn)},
            "ViT": {"val_accuracy": round(vit_acc, 4),
                    "n_parametres": count_parameters(vit)},
        }

        print(f"\n  ### CNN ###")
        print(classification_report(cnn_l, cnn_p, target_names=class_names, digits=3))
        print(f"  ### ViT ###")
        print(classification_report(vit_l, vit_p, target_names=class_names, digits=3))

    print_metrics_table(all_results)
    print(f"\nTerminé.")


if __name__ == "__main__":
    main()