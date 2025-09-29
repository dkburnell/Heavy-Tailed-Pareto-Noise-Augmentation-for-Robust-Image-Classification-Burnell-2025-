# Final code for arXiv paper
# To get accurate results, please make sure CIFAR-10 downloads properly and is used
# !/usr/bin/env python3
# Code was run on laptop with cpu only (no GPU)
# Code saves plots to:  C:\Python code\Machine Learning
# Robustness with Gaussian vs Lomax augmentation, averaged over multiple seeds.
# Saves line plots + heatmaps (Gaussian σ sweep, Lomax α-λ grid) averaged over seeds.

import os, math, time, traceback, csv
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader, random_split

# ------------------ user paths ------------------
# Where to save all figures and tables (Windows path requested)
FIG_DIR = r"C:\Python code\Machine Learning\figures"
os.makedirs(FIG_DIR, exist_ok=True)

# Also drop CSV/XLSX summaries here:
DOWNLOADS = r"C:\Python code\Machine Learning"
os.makedirs(DOWNLOADS, exist_ok=True)
RESULTS_MEAN_STD_CSV  = os.path.join(DOWNLOADS, "pareto_vs_gaussian_results_mean_std.csv")
RESULTS_LAST_RUN_CSV  = os.path.join(DOWNLOADS, "pareto_vs_gaussian_results.csv")
GAUSS_SWEEP_CSV       = os.path.join(DOWNLOADS, "gaussian_sweep_mean_std.csv")
LOMAX_GRID_CSV        = os.path.join(DOWNLOADS, "lomax_grid_mean_std.csv")
MATCHED_GRID_CSV      = os.path.join(DOWNLOADS, "matched_gaussian_grid_mean_std.csv")
EXCEL_SUMMARY_XLSX    = os.path.join(DOWNLOADS, "pareto_vs_gaussian_summary.xlsx")

# ------------------ toggles ------------------
FAST = False
EPOCHS = 40
NUM_SEEDS = 10
BASE_SEED = 0

# Train-time augmentation settings
TRAIN_P = 0.7
GAUSS_TRAIN_SIGMA = (0.05, 0.20)
LOMAX_TRAIN_ALPHA = (0.8, 3.0)
LOMAX_TRAIN_LAMBDA = (0.10, 0.25)

# Validation split
VAL_FRAC = 0.1  # 10% of test data used for validation (45,000 for testing 5000 for validation)
BATCH_TRAIN = 64  # 64 images used for each SGD step during training
BATCH_EVAL  = 128 # 128 images used for each test and evaluation step

# Quantile match for “matched Gaussian” comparisons (not used in this paper)
Q_MATCH_P = 0.95

# Test sweeps
ALPHAS  = [0.6, 0.8, 1.2, 1.6, 2.0]
LAMBDAS = [0.10, 0.15, 0.20, 0.25, 0.30]
SIGMAS  = [0.05, 0.10, 0.15, 0.20, 0.25]

# =========================
# 1) Noise utilities
# =========================
def symmetric_lomax(size, alpha=2.5, lam=1.0, device="cpu"):
    u = torch.rand(size, device=device).clamp_min(1e-12)
    y = lam * (u.pow(-1.0/alpha) - 1.0)  # one-sided magnitude for inverse Loman sampling
    s = torch.where(torch.rand(size, device=device) < 0.5,
                    torch.tensor(-1.0, device=device),
                    torch.tensor(1.0,  device=device))
    return s * y

def add_lomax_noise(x, p=0.7, alpha_range=(0.8,3.0), lam_range=(0.10,0.25)):
    if torch.rand(1).item() > p:
        return x
    alpha = float(torch.empty(1, device=x.device).uniform_(*alpha_range))
    lam   = float(torch.empty(1, device=x.device).uniform_(*lam_range))
    z = symmetric_lomax(x.shape, alpha=alpha, lam=1.0, device=x.device)
    return torch.clamp(x + lam * z, 0.0, 1.0)

def add_gaussian_noise(x, p=0.7, sigma_range=(0.05,0.20)):
    if torch.rand(1).item() > p:
        return x
    sigma = float(torch.empty(1, device=x.device).uniform_(*sigma_range))
    z = torch.randn_like(x)
    return torch.clamp(x + sigma * z, 0.0, 1.0)

# =========================
# 1.1) Note: Quantile matching helpers not used in the output in paper
# =========================
def _gaussian_abs_quantile(p: float) -> float:
    u = torch.tensor([(1.0 + p) / 2.0])
    q = torch.distributions.Normal(0.0, 1.0).icdf(u).item()
    return float(q)

def lomax_abs_quantile(p: float, alpha: float, lam: float) -> float:
    return lam * ((1.0 - p) ** (-1.0 / alpha) - 1.0)

def sigma_from_lomax_quantile(alpha: float, lam: float, p: float) -> float:
    qG = _gaussian_abs_quantile(p)
    qL = lomax_abs_quantile(p, alpha, lam)
    return qL / max(qG, 1e-12)

# =========================
# 2) Compact Color CNN
# =========================
class SmallColorCNN(nn.Module):
    def __init__(self, in_ch=3, num_classes=10):
        super().__init__()
        self.conv1 = nn.Conv2d(in_ch, 64, 3, padding=1)
        self.gn1   = nn.GroupNorm(8, 64)
        self.conv2 = nn.Conv2d(64, 128, 3, padding=1)
        self.gn2   = nn.GroupNorm(16, 128)
        self.pool  = nn.MaxPool2d(2,2)  # 32->16->8
        self.head  = nn.Sequential(
            nn.Conv2d(128, 256, 3, padding=1),
            nn.SiLU(),
            nn.AdaptiveAvgPool2d(1),
        )
        self.fc    = nn.Linear(256, num_classes)
        self.apply(self._init_weights)
# AdaptiveAvgPool2d(1) is global average pooling
    def _init_weights(self, m):
        if isinstance(m, (nn.Conv2d, nn.Linear)):
            nn.init.kaiming_normal_(m.weight, nonlinearity='relu')
            if m.bias is not None:
                nn.init.zeros_(m.bias)

    def forward(self, x):
        x = self.pool(F.silu(self.gn1(self.conv1(x))))  # 32 -> 16
        x = self.pool(F.silu(self.gn2(self.conv2(x))))  # 16 -> 8
        x = self.head(x).view(x.size(0), -1)
        return self.fc(x)

# =========================
# 3) Loss
# =========================
class FocalLoss(nn.Module):
    def __init__(self, gamma=2.0, reduction='mean'):
        super().__init__()
        self.gamma = gamma
        self.reduction = reduction
    def forward(self, logits, targets):
        ce = F.cross_entropy(logits, targets, reduction='none')
        pt = torch.exp(-ce)
        loss = ((1 - pt) ** self.gamma) * ce
        return loss.mean() if self.reduction == 'mean' else loss.sum()

# =========================
# 4) Dataset (CIFAR10 or synthetic fallback(need to use CIFAR-10 for paper results)
# =========================
class SyntheticColor(Dataset):
    def __init__(self, n=10000, size=32, num_classes=10, seed=0):
        super().__init__()
        g = torch.Generator().manual_seed(seed)
        self.x = torch.zeros(n, 3, size, size)
        self.y = torch.randint(0, num_classes, (n,), generator=g)
        yy, xx = torch.meshgrid(torch.arange(size), torch.arange(size), indexing='ij')
        yy = yy.float(); xx = xx.float()
        for i in range(n):
            c = int(self.y[i]); img = torch.zeros(3, size, size)
            base = torch.tensor([(c*23)%256/255.0, (c*47)%256/255.0, (c*89)%256/255.0]).view(3,1,1)
            img += base * 0.4
            k = 3 + (c % 4)
            for _ in range(k):
                cx = int(torch.randint(4, size-4, (1,), generator=g))
                cy = int(torch.randint(4, size-4, (1,), generator=g))
                r  = int(2 + (c % 5))
                mask = (yy - cy)**2 + (xx - cx)**2 <= r*r
                col = torch.rand(3,1,1, generator=g) * 0.6
                for ch in range(3):
                    img[ch][mask] = torch.clamp(img[ch][mask] + col[ch].item(), 0.0, 1.0)
            img = F.avg_pool2d(img.unsqueeze(0), 3, stride=1, padding=1).squeeze(0)
            self.x[i] = img.clamp(0.0, 1.0)
        self.x = torch.clamp(self.x + 0.01*torch.randn_like(self.x), 0.0, 1.0)
    def __len__(self): return self.x.size(0)
    def __getitem__(self, idx): return self.x[idx], self.y[idx]

def get_color_datasets():
    from torchvision import datasets, transforms
    tfm = transforms.ToTensor()
    train = datasets.CIFAR10(root="./data", train=True, download=True, transform=tfm)
    test  = datasets.CIFAR10(root="./data", train=False, download=True, transform=tfm)
    print("Dataset = CIFAR-10", flush=True)
    return train, test, True

# =========================
# 5) Train & Eval
# =========================
def train_one_epoch(model, loader, optimizer, device,
                    aug_kind="none", p=0.0,
                    gauss_sigma=(0.05,0.20),
                    lomax_alpha=(0.8,3.0),
                    lomax_lambda=(0.10,0.25),
                    use_focal=True):
    model.train()
    criterion = FocalLoss(gamma=2.0) if use_focal else nn.CrossEntropyLoss()
    total, correct, total_loss = 0, 0, 0.0
    for x, y in loader:
        x = x.to(device).float(); y = y.to(device).long()
        if aug_kind == "gauss":
            x = add_gaussian_noise(x, p=p, sigma_range=gauss_sigma)
        elif aug_kind == "lomax":
            x = add_lomax_noise(x, p=p, alpha_range=lomax_alpha, lam_range=lomax_lambda)
        logits = model(x)
        loss = criterion(logits, y)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 5.0)
        optimizer.step()
        total_loss += loss.item() * x.size(0)
        pred = logits.argmax(1)
        correct += (pred == y).sum().item()
        total += x.size(0)
    return total_loss/total, correct/total

@torch.no_grad()
def eval_clean(model, loader, device):
    model.eval(); total, correct = 0, 0
    for x, y in loader:
        x = x.to(device).float(); y = y.to(device).long()
        pred = model(x).argmax(1)
        correct += (pred == y).sum().item(); total += x.size(0)
    return correct/total

@torch.no_grad()
def eval_loss(model, loader, device):
    model.eval(); total, n = 0.0, 0
    for x, y in loader:
        x = x.to(device).float(); y = y.to(device).long()
        logits = model(x)
        total += F.cross_entropy(logits, y, reduction='sum').item()
        n += x.size(0)
    return total / max(1, n)

@torch.no_grad()
def eval_lomax(model, loader, device, alpha=2.0, lam=0.20):
    model.eval(); total, correct = 0, 0
    for x, y in loader:
        x = x.to(device).float(); y = y.to(device).long()
        z = symmetric_lomax(x.shape, alpha=alpha, lam=1.0, device=device)
        x = torch.clamp(x + lam * z, 0.0, 1.0)
        pred = model(x).argmax(1)
        correct += (pred == y).sum().item(); total += x.size(0)
    return correct/total

@torch.no_grad()
def eval_gaussian(model, loader, device, sigma=0.20):
    model.eval(); total, correct = 0, 0
    for x, y in loader:
        x = x.to(device).float(); y = y.to(device).long()
        x = torch.clamp(x + sigma * torch.randn_like(x), 0.0, 1.0)
        pred = model(x).argmax(1)
        correct += (pred == y).sum().item(); total += x.size(0)
    return correct/total

# =========================
# 6) Early stopping (on validation LOSS)
# =========================
class EarlyStopping:
    def __init__(self, patience=5, min_delta=1e-3, mode="max", restore_best=True, ckpt_path=None):
        assert mode in ("max", "min")
        self.patience = patience
        self.min_delta = min_delta
        self.mode = mode
        self.restore_best = restore_best
        self.ckpt_path = ckpt_path
        self.best = None
        self.num_bad = 0
        self.best_state = None

    def _is_improved(self, current):
        if self.best is None:
            return True
        if self.mode == "max":
            return current > self.best + self.min_delta
        else:
            return current < self.best - self.min_delta

    def step(self, metric, model):
        improved = self._is_improved(metric)
        if improved:
            self.best = metric
            self.num_bad = 0
            if self.restore_best:
                self.best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            if self.ckpt_path:
                torch.save(model.state_dict(), self.ckpt_path)
        else:
            self.num_bad += 1
        return self.num_bad >= self.patience

    def restore(self, model):
        if self.restore_best and self.best_state is not None:
            model.load_state_dict(self.best_state)
        elif self.ckpt_path and os.path.isfile(self.ckpt_path):
            model.load_state_dict(torch.load(self.ckpt_path, map_location="cpu"))

# =========================
# 7) Plotting helpers
# =========================
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

def save_gaussian_lines_mean(mean_by_method, std_by_method, sigmas, out_path):
    methods = list(mean_by_method.keys())
    fig, ax = plt.subplots(1,1, figsize=(6.4, 4.4))
    for m in methods:
        mu = mean_by_method[m]
        sd = std_by_method[m]
        ax.plot(sigmas, mu, marker='o', label=m)
        ax.fill_between(sigmas, mu - sd, mu + sd, alpha=0.2)
    ax.set_xlabel(r"$\sigma$ (Gaussian std.)")
    ax.set_ylabel("Accuracy")
    ax.set_ylim(0, 1.0)
    ax.set_title("Accuracy vs. σ (Gaussian test noise) — mean ± std over seeds")
    ax.legend()
    fig.savefig(out_path, dpi=220, bbox_inches="tight")
    plt.close(fig)

def save_gaussian_heatmap_mean(mean_by_method, sigmas, out_path):
    methods = list(mean_by_method.keys())
    M, S = len(methods), len(sigmas)
    grid = np.zeros((M, S), dtype=float)
    for i, m in enumerate(methods):
        grid[i, :] = mean_by_method[m]
    fig, ax = plt.subplots(1,1, figsize=(6.0, 2.8), constrained_layout=True)
    im = ax.imshow(grid, vmin=0.0, vmax=1.0, origin='lower', aspect='auto')
    ax.set_xticks(range(S)); ax.set_xticklabels([f"{s:.2f}" for s in sigmas])
    ax.set_yticks(range(M)); ax.set_yticklabels(methods)
    ax.set_xlabel(r"$\sigma$ (Gaussian std.)")
    ax.set_title("Robustness under Gaussian noise (σ) — mean over seeds")
    for i in range(M):
        for j in range(S):
            ax.text(j, i, f"{100*grid[i,j]:.0f}", ha='center', va='center', fontsize=8,
                    color='white' if grid[i,j]<0.5 else 'black')
    cbar = fig.colorbar(im, ax=ax, shrink=0.9); cbar.set_label("Accuracy")
    fig.savefig(out_path, dpi=220)
    plt.close(fig)

def save_lomax_lines_mean(mean_grids_by_method, std_grids_by_method, alphas, lambdas, out_path):
    methods = list(mean_grids_by_method.keys())
    fig = plt.figure(figsize=(6.8, 5.2))
    cols = math.ceil(len(alphas)/2)
    for a_idx, alpha in enumerate(alphas):
        ax = plt.subplot(2, cols, a_idx+1)
        for m in methods:
            mu = mean_grids_by_method[m][a_idx, :]
            sd = std_grids_by_method[m][a_idx, :]
            ax.plot(lambdas, mu, marker="o", label=m)
            ax.fill_between(lambdas, mu - sd, mu + sd, alpha=0.2)
        ax.set_ylim(0, 1.0)
        ax.set_title(rf"$\alpha={alpha:.1f}$")
        ax.set_xlabel(r"$\lambda$ (Lomax scale)")
        ax.set_ylabel("Accuracy")
        if a_idx == 0:
            ax.legend()
    plt.suptitle("Accuracy vs. λ at fixed α (Lomax test noise) — mean ± std over seeds")
    plt.tight_layout(rect=[0,0,1,0.95])
    plt.savefig(out_path, dpi=220)
    plt.close()

def save_lomax_heatmap_grid_mean(mean_grids_by_method, alphas, lambdas, out_path):
    methods = list(mean_grids_by_method.keys())
    A, L = len(alphas), len(lambdas)
    fig, axes = plt.subplots(1, len(methods), figsize=(4.0*len(methods), 3.6), constrained_layout=True)
    if len(methods) == 1:
        axes = [axes]
    for ax, m in zip(axes, methods):
        grid = mean_grids_by_method[m]
        im = ax.imshow(grid, vmin=0.0, vmax=1.0, origin='lower', aspect='auto')
        ax.set_xticks(range(L)); ax.set_xticklabels([f"{l:.2f}" for l in lambdas])
        ax.set_yticks(range(A)); ax.set_yticklabels([f"{a:.1f}" for a in alphas])
        ax.set_xlabel(r"$\lambda$ (Lomax scale)")
        ax.set_ylabel(r"$\alpha$ (Lomax shape)")
        ax.set_title(m)
        for i in range(A):
            for j in range(L):
                ax.text(j, i, f"{100*grid[i,j]:.0f}", ha='center', va='center', fontsize=8,
                        color='white' if grid[i,j]<0.5 else 'black')
    cbar = fig.colorbar(im, ax=axes, shrink=0.85)
    cbar.set_label("Accuracy")
    fig.savefig(out_path, dpi=220)
    plt.close(fig)

# =========================
# 8) Run one config
# =========================
def run_experiment(label, seed_idx, train_cfg, epochs, train_loader, val_loader, test_loader, device):
    # per-seed manual seeds
    torch.manual_seed(seed_idx)
    np.random.seed(seed_idx)

    model = SmallColorCNN(in_ch=3, num_classes=10).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)
    ckpt_path = os.path.join(FIG_DIR, f"{label.replace(' ','_').replace('(','').replace(')','')}_seed{seed_idx}_best.pt")
    stopper = EarlyStopping(patience=5, min_delta=1e-3, mode="max", restore_best=True, ckpt_path=ckpt_path)

    print(f"\n=== {label} [seed={seed_idx}] ===")
    for ep in range(1, epochs+1):
        t0 = time.time()
        tr_loss, tr_acc = train_one_epoch(
            model, train_loader, opt, device,
            aug_kind=train_cfg["kind"],
            p=train_cfg["p"],
            gauss_sigma=train_cfg.get("gauss_sigma", GAUSS_TRAIN_SIGMA),
            lomax_alpha=train_cfg.get("lomax_alpha", LOMAX_TRAIN_ALPHA),
            lomax_lambda=train_cfg.get("lomax_lambda", LOMAX_TRAIN_LAMBDA),
            use_focal=True
        )
        dt = time.time() - t0
        val_acc  = eval_clean(model, val_loader, device)
        val_loss = eval_loss(model, val_loader, device)
        print(f"[{label}][seed={seed_idx}] Epoch {ep:02d} | loss {tr_loss:.4f} | "
              f"train_acc {tr_acc:.3f} | val_acc {val_acc:.3f} | val_loss {val_loss:.4f} | {dt:.1f}s", flush=True)
        # Early stopping uses validation loss (maximize -val_loss)
        if stopper.step(-val_loss, model):
            print(f"[{label}][seed={seed_idx}] Early stopping at epoch {ep} (best val_loss={-stopper.best:.4f})", flush=True)
            break

    stopper.restore(model)

    clean = eval_clean(model, test_loader, device)
    lomax_ref = eval_lomax(model, test_loader, device, alpha=2.0, lam=0.20)
    print(f"[{label}][seed={seed_idx}] test_clean {clean:.3f} | test_lomax(alpha=2.0,lambda=0.20) {lomax_ref:.3f}", flush=True)

    return dict(model=model, clean=clean, lomax_ref=lomax_ref)

# =========================
# 9) Main multi-seed pipeline
# =========================
def main():
    device = "cpu"

    # data
    train_ds, test_ds, used_cifar = get_color_datasets()

    # fixed val split for reproducibility across seeds
    n_train = len(train_ds)
    n_val = max(1, int(n_train * VAL_FRAC))
    n_tr  = n_train - n_val
    torch.manual_seed(12345)  # fixed split seed
    train_split, val_split = random_split(train_ds, [n_tr, n_val])

    # loaders
    train_loader = DataLoader(train_split, batch_size=BATCH_TRAIN, shuffle=True,  num_workers=0)
    val_loader   = DataLoader(val_split,   batch_size=BATCH_EVAL,  shuffle=False, num_workers=0)
    test_loader  = DataLoader(test_ds,     batch_size=BATCH_EVAL,  shuffle=False, num_workers=0)
    print(f"Dataset = {'CIFAR-10' if used_cifar else 'SyntheticColor'}", flush=True)

    # configs
    cfg_baseline = dict(kind="none",  p=0.0)
    cfg_gauss    = dict(kind="gauss", p=TRAIN_P, gauss_sigma=GAUSS_TRAIN_SIGMA)
    cfg_lomax    = dict(kind="lomax", p=TRAIN_P, lomax_alpha=LOMAX_TRAIN_ALPHA, lomax_lambda=LOMAX_TRAIN_LAMBDA)

    methods = ["Baseline", "Gaussian-aug", "Lomax-aug"]
    cfgs = {"Baseline": cfg_baseline, "Gaussian-aug": cfg_gauss, "Lomax-aug": cfg_lomax}

    # storage over seeds
    clean_seeds = {m: [] for m in methods}
    lomax_ref_seeds = {m: [] for m in methods}

    # robustness sweeps (store per-seed arrays)
    gauss_sweeps = {m: [] for m in methods}  # list of arrays len(SIGMAS)
    lomax_grids  = {m: [] for m in methods}  # list of arrays shape (A,L)
    matched_grids = {m: [] for m in methods} # Gaussian matched sigma grid A x L

    # run seeds
    for s in range(BASE_SEED, BASE_SEED + NUM_SEEDS):
        # run each method per seed
        trained = {}
        for m in methods:
            res = run_experiment(m, s, cfgs[m], EPOCHS, train_loader, val_loader, test_loader, device)
            trained[m] = res
            clean_seeds[m].append(res["clean"])
            lomax_ref_seeds[m].append(res["lomax_ref"])

        # per-seed robustness evaluations
        # Gaussian σ sweep
        for m in methods:
            model = trained[m]["model"]
            ys = []
            for sigma in SIGMAS:
                ys.append(eval_gaussian(model, test_loader, device, sigma=sigma))
            gauss_sweeps[m].append(np.array(ys, dtype=float))

        # Lomax α-λ grid
        for m in methods:
            model = trained[m]["model"]
            grid = np.zeros((len(ALPHAS), len(LAMBDAS)), dtype=float)
            for ai, a in enumerate(ALPHAS):
                for li, lam in enumerate(LAMBDAS):
                    grid[ai, li] = eval_lomax(model, test_loader, device, alpha=a, lam=lam)
            lomax_grids[m].append(grid)

        # Matched Gaussian grid (σ matches Lomax at p-quantile)
        for m in methods:
            model = trained[m]["model"]
            grid = np.zeros((len(ALPHAS), len(LAMBDAS)), dtype=float)
            for ai, a in enumerate(ALPHAS):
                for li, lam in enumerate(LAMBDAS):
                    sigma = sigma_from_lomax_quantile(a, lam, Q_MATCH_P)
                    grid[ai, li] = eval_gaussian(model, test_loader, device, sigma=sigma)
            matched_grids[m].append(grid)

    # compute mean/std over seeds
    def mean_std_1d(list_of_arrays):
        A = np.stack(list_of_arrays, axis=0)  # S x K
        return A.mean(axis=0), A.std(axis=0, ddof=1)

    def mean_std_2d(list_of_mats):
        A = np.stack(list_of_mats, axis=0)  # S x A x L
        return A.mean(axis=0), A.std(axis=0, ddof=1)

    clean_mean = {m: float(np.mean(clean_seeds[m])) for m in methods}
    clean_std  = {m: float(np.std(clean_seeds[m], ddof=1)) for m in methods}
    lomax_ref_mean = {m: float(np.mean(lomax_ref_seeds[m])) for m in methods}
    lomax_ref_std  = {m: float(np.std(lomax_ref_seeds[m], ddof=1)) for m in methods}

    gauss_mean = {}
    gauss_std  = {}
    for m in methods:
        mu, sd = mean_std_1d(gauss_sweeps[m])
        gauss_mean[m], gauss_std[m] = mu, sd

    lomax_mean = {}
    lomax_std  = {}
    for m in methods:
        mu, sd = mean_std_2d(lomax_grids[m])
        lomax_mean[m], lomax_std[m] = mu, sd

    matched_mean = {}
    matched_std  = {}
    for m in methods:
        mu, sd = mean_std_2d(matched_grids[m])
        matched_mean[m], matched_std[m] = mu, sd

    # --------- Print summary to console ----------
    def pct(x): return f"{100*x:.1f}"
    print(f"\n=== Summary over {NUM_SEEDS} seeds ({'CIFAR-10' if used_cifar else 'SyntheticColor'}) ===")
    for m in methods:
        print(f"{m:13s} | Clean {pct(clean_mean[m])} ± {pct(clean_std[m])} | "
              f"Lomax(α=2,λ=0.20) {pct(lomax_ref_mean[m])} ± {pct(lomax_ref_std[m])}")

    # --------- Save small CSV summaries ----------
    try:
        with open(RESULTS_MEAN_STD_CSV, "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["Method","Clean_mean","Clean_std","Lomax_a2_lam020_mean","Lomax_a2_lam020_std"])
            for m in methods:
                w.writerow([m, f"{clean_mean[m]:.4f}", f"{clean_std[m]:.4f}",
                               f"{lomax_ref_mean[m]:.4f}", f"{lomax_ref_std[m]:.4f}"])
        print(f"[Saved] Mean±Std CSV -> {RESULTS_MEAN_STD_CSV}")
    except Exception as e:
        print("[WARN] Could not save mean/std CSV:", e)

    # Save last-run (seed=last) quick CSV too
    try:
        with open(RESULTS_LAST_RUN_CSV, "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["Method","CleanAcc","LomaxAcc_alpha2_lambda0.20"])
            # last-seed values:
            for m in methods:
                w.writerow([m,
                    f"{clean_seeds[m][-1]:.4f}",
                    f"{lomax_ref_seeds[m][-1]:.4f}"])
        print(f"[Saved] Last-run CSV -> {RESULTS_LAST_RUN_CSV}")
    except Exception as e:
        print("[WARN] Could not save last-run CSV:", e)

    # Save Gaussian sweep mean/std CSV
    try:
        with open(GAUSS_SWEEP_CSV, "w", newline="") as f:
            w = csv.writer(f)
            header = ["Method"] + [f"mu_sigma={s:.2f}" for s in SIGMAS] + [f"sd_sigma={s:.2f}" for s in SIGMAS]
            w.writerow(header)
            for m in methods:
                row = [m] + [f"{v:.4f}" for v in gauss_mean[m]] + [f"{v:.4f}" for v in gauss_std[m]]
                w.writerow(row)
        print(f"[Saved] Gaussian sweep mean/std CSV -> {GAUSS_SWEEP_CSV}")
    except Exception as e:
        print("[WARN] Could not save Gaussian sweep CSV:", e)

    # Save Lomax grid mean/std CSV (flattened)
    try:
        with open(LOMAX_GRID_CSV, "w", newline="") as f:
            w = csv.writer(f)
            header = ["Method","alpha","lambda","mean","std"]
            w.writerow(header)
            for m in methods:
                for ai, a in enumerate(ALPHAS):
                    for li, lam in enumerate(LAMBDAS):
                        w.writerow([m, a, lam,
                                    f"{lomax_mean[m][ai,li]:.4f}",
                                    f"{lomax_std[m][ai,li]:.4f}"])
        print(f"[Saved] Lomax grid mean/std CSV -> {LOMAX_GRID_CSV}")
    except Exception as e:
        print("[WARN] Could not save Lomax grid CSV:", e)

    # Save Matched Gaussian grid mean/std CSV
    try:
        with open(MATCHED_GRID_CSV, "w", newline="") as f:
            w = csv.writer(f)
            header = ["Method","alpha","lambda","mean","std","matched_sigma(p=%.2f)"%Q_MATCH_P]
            w.writerow(header)
            for m in methods:
                for ai, a in enumerate(ALPHAS):
                    for li, lam in enumerate(LAMBDAS):
                        sig = sigma_from_lomax_quantile(a, lam, Q_MATCH_P)
                        w.writerow([m, a, lam,
                                    f"{matched_mean[m][ai,li]:.4f}",
                                    f"{matched_std[m][ai,li]:.4f}",
                                    f"{sig:.4f}"])
        print(f"[Saved] Matched Gaussian grid mean/std CSV -> {MATCHED_GRID_CSV}")
    except Exception as e:
        print("[WARN] Could not save matched grid CSV:", e)

    # Excel workbook (optional)
    try:
        import pandas as pd
        with pd.ExcelWriter(EXCEL_SUMMARY_XLSX, engine="xlsxwriter") as xlw:
            # table: main mean/std
            main_rows = []
            for m in methods:
                main_rows.append({
                    "Method": m,
                    "Clean_mean": clean_mean[m], "Clean_std": clean_std[m],
                    "Lomax(α=2,λ=0.20)_mean": lomax_ref_mean[m], "Lomax(α=2,λ=0.20)_std": lomax_ref_std[m]
                })
            pd.DataFrame(main_rows).to_excel(xlw, sheet_name="Summary", index=False)

            # gaussian sweep
            rows = []
            for m in methods:
                row = {"Method": m}
                for i, s in enumerate(SIGMAS):
                    row[f"mu_sigma={s:.2f}"] = gauss_mean[m][i]
                for i, s in enumerate(SIGMAS):
                    row[f"sd_sigma={s:.2f}"] = gauss_std[m][i]
                rows.append(row)
            pd.DataFrame(rows).to_excel(xlw, sheet_name="GaussianSweep", index=False)

            # lomax grid
            rows = []
            for m in methods:
                for ai, a in enumerate(ALPHAS):
                    for li, lam in enumerate(LAMBDAS):
                        rows.append({
                            "Method": m, "alpha": a, "lambda": lam,
                            "mean": lomax_mean[m][ai,li],
                            "std":  lomax_std[m][ai,li],
                        })
            pd.DataFrame(rows).to_excel(xlw, sheet_name="LomaxGrid", index=False)

            # matched grid
            rows = []
            for m in methods:
                for ai, a in enumerate(ALPHAS):
                    for li, lam in enumerate(LAMBDAS):
                        rows.append({
                            "Method": m, "alpha": a, "lambda": lam,
                            "mean": matched_mean[m][ai,li],
                            "std":  matched_std[m][ai,li],
                            f"sigma_match_p{int(100*Q_MATCH_P)}": sigma_from_lomax_quantile(a, lam, Q_MATCH_P)
                        })
            pd.DataFrame(rows).to_excel(xlw, sheet_name="MatchedGrid", index=False)
        print(f"[Saved] Excel summary -> {EXCEL_SUMMARY_XLSX}")
    except Exception as e:
        print("[WARN] Could not save Excel (pandas/xlsxwriter not available?):", e)

    # --------- FIGURES (SAVED TO FIG_DIR) ----------
    # Gaussian line plot with error bands
    save_gaussian_lines_mean(
        mean_by_method=gauss_mean,
        std_by_method=gauss_std,
        sigmas=SIGMAS,
        out_path=os.path.join(FIG_DIR, "sigma_lineplots_gaussian_test_mean_std.png")
    )

    # Gaussian heatmap (mean)
    save_gaussian_heatmap_mean(
        mean_by_method=gauss_mean,
        sigmas=SIGMAS,
        out_path=os.path.join(FIG_DIR, "robustness_heatmaps_gaussian_test_mean.png")
    )

    # Lomax lines per alpha (mean ± std)
    save_lomax_lines_mean(
        mean_grids_by_method=lomax_mean,
        std_grids_by_method=lomax_std,
        alphas=ALPHAS,
        lambdas=LAMBDAS,
        out_path=os.path.join(FIG_DIR, "lambda_lineplots_lomax_test_mean_std.png")
    )

    # Lomax heatmaps (mean) — one panel per method
    save_lomax_heatmap_grid_mean(
        mean_grids_by_method=lomax_mean,
        alphas=ALPHAS,
        lambdas=LAMBDAS,
        out_path=os.path.join(FIG_DIR, "robustness_heatmaps_lomax_test_mean.png")
    )

    print(f"\n[Saved] Plots -> {FIG_DIR}")

if __name__ == "__main__":
    main()
