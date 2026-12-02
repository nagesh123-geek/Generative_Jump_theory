import os
import math
import numpy as np

import torch
import torch.nn as nn
import torch.nn.functional as F

from torch.utils.data import DataLoader, TensorDataset


# ============================================================
# CONFIGURATION
# ============================================================

DATA_PATH = "../ENHANCE_SAMPLING/TRPCAGE/10_DATA_TRPCAGE.npy"
SAVE_DIR = "trpcage_jump_gm"

DIM = 38

EPOCHS = 50000
BATCH_SIZE = 4096
LR = 1e-4

D_MODEL = 256
HEADS = 4
LAYERS = 4
DROPOUT = 0.1

N_BINS = 512
BIN_LIMIT = 8.0

T_MAX = 0.97

NUM_WORKERS = 4

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

os.makedirs(SAVE_DIR, exist_ok=True)


# ============================================================
# DESTINATION GRID
# ============================================================

GRID = torch.linspace(-BIN_LIMIT,BIN_LIMIT,N_BINS,device=DEVICE)


# ============================================================
# TIME EMBEDDING
# ============================================================

class TimeEmbedding(nn.Module):

    def __init__(self, dim):

        super().__init__()

        self.dim = dim

    def forward(self, t):

        half = self.dim // 2

        frequencies = torch.exp(-math.log(10000.0)* torch.arange(half,device=t.device,dtype=t.dtype) / half)

        angles = t[:, None] * frequencies[None, :]

        return torch.cat([torch.sin(angles),torch.cos(angles)],dim=-1)


# ============================================================
# TRANSFORMER GENERATOR
# ============================================================

class JumpGenerator(nn.Module):

    def __init__(self):

        super().__init__()

        self.input_embedding = nn.Linear(1,D_MODEL)

        self.position_embedding = nn.Parameter(torch.randn(1, DIM, D_MODEL) * 0.02)

        self.time_embedding = TimeEmbedding(D_MODEL)

        self.time_projection = nn.Sequential(
            nn.Linear(D_MODEL, D_MODEL),
            nn.GELU(),
            nn.Linear(D_MODEL, D_MODEL))

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=D_MODEL,
            nhead=HEADS,
            dim_feedforward=4 * D_MODEL,
            dropout=DROPOUT,
            activation="gelu",
            batch_first=True,
            norm_first=True)

        self.transformer = nn.TransformerEncoder(
            encoder_layer,
            num_layers=LAYERS)

        self.norm = nn.LayerNorm(D_MODEL)

        # One positive jump rate per coordinate
        self.rate_head = nn.Linear(D_MODEL,1)

        # Categorical destination distribution
        self.destination_head = nn.Linear(D_MODEL,N_BINS)

    def forward(self, x, t):

        # x: [B, 38]

        h = self.input_embedding(x.unsqueeze(-1))

        h = h + self.position_embedding

        time = self.time_projection(self.time_embedding(t))

        h = h + time.unsqueeze(1)

        h = self.transformer(h)

        h = self.norm(h)

        rate = F.softplus(self.rate_head(h).squeeze(-1))

        logits = self.destination_head(h)

        return rate, logits


# ============================================================
# CONDITIONAL JUMP TARGET
# ============================================================

def conditional_jump_target(x, z, t, eps):

    """
    Constructs the analytical conditional jump
    intensity and destination distribution.

    x:   [B, D]
    z:   [B, D]
    t:   [B]
    eps: [B, D]

    Returns:
        target_rate: [B, D]
        target_J:    [B, D, N_BINS]
    """

    s = (1.0 - t).clamp_min(1e-5)

    s3 = s[:, None]

    # --------------------------------------------------------
    # Conditional jump intensity
    # --------------------------------------------------------

    # Stable equivalent of:
    # k(x) = x^2 - (t+1)xz - (1-t)^2 + tz^2
    #
    # Because x = tz + (1-t)*eps

    k_scaled = eps * (eps - z) - 1.0

    target_rate = (F.relu(k_scaled)/ s3)

    # --------------------------------------------------------
    # Conditional jump destination distribution
    # --------------------------------------------------------

    grid = GRID.view(1, 1, N_BINS)

    t3 = t[:, None, None]

    s_grid = s[:, None, None]

    z3 = z.unsqueeze(-1)

    mean = t3 * z3

    # -k(y) = (1-t)^2 - (y-tz)(y-z)
    neg_k = (s_grid.square()- (grid - mean) * (grid - z3))

    neg_k = F.relu(neg_k)

    # Gaussian log density
    log_pdf = (-0.5 * ((grid - mean) / s_grid).square()- torch.log(s_grid)- 0.5 * math.log(2.0 * math.pi))

    # log of destination weights
    log_weights = torch.where(
        neg_k > 0,
        torch.log(neg_k.clamp_min(1e-30)) + log_pdf,
        torch.full_like(neg_k, -1e9))

    # Numerical fallback if no grid point falls
    # inside the theoretical support
    valid = (neg_k > 0).any(dim=-1,keepdim=True)

    fallback = (-0.5 * ((grid - mean) / s_grid).square())

    log_weights = torch.where(valid,log_weights,fallback)

    target_J = torch.softmax(log_weights,dim=-1)

    return target_rate, target_J


# ============================================================
# GENERATOR MATCHING LOSS
# ============================================================

def generator_matching_loss(predicted_rate,predicted_logits,target_rate,target_J):

    predicted_J = torch.softmax(
        predicted_logits,
        dim=-1
    )

    # Jump rate measures
    Q_target = (target_rate.unsqueeze(-1)* target_J)

    Q_pred = (predicted_rate.unsqueeze(-1)* predicted_J)

    # Infinitesimal KL / Bregman objective
    loss = (Q_pred- Q_target * torch.log(Q_pred + 1e-10))

    loss = loss.sum(dim=-1).mean()

    return loss


# ============================================================
# TRAINING
# ============================================================

def main():

    print("Loading Trp-cage data...")

    data = np.load(DATA_PATH).astype(np.float32)

    assert data.ndim == 2
    assert data.shape[1] == DIM, (f"Expected [N, {DIM}], got {data.shape}")

    data = torch.tensor(data,dtype=torch.float32)

    loader = DataLoader(
        TensorDataset(data),
        batch_size=BATCH_SIZE,
        shuffle=True,
        drop_last=True,
        num_workers=NUM_WORKERS,
        pin_memory=True)

    model = JumpGenerator().to(DEVICE)

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=LR,
        weight_decay=1e-5)

    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer,
        T_max=EPOCHS)

    print("Starting Generator Matching training")

    for epoch in range(1, EPOCHS + 1):

        model.train()

        total_loss = 0.0
        total_rate = 0.0
        total_pred_rate = 0.0

        n_batches = 0

        for (z,) in loader:

            z = z.to(DEVICE,non_blocking=True)

            B = z.shape[0]

            # ------------------------------------------------
            # Sample base Gaussian noise
            # ------------------------------------------------

            eps = torch.randn_like(z)

            # ------------------------------------------------
            # Sample time
            # ------------------------------------------------

            t = (torch.rand(B, device=DEVICE)* T_MAX)

            s = 1.0 - t[:, None]

            # Conditional probability path:
            # x_t = t*z + (1-t)*eps

            x = t[:, None] * z + s * eps

            # ------------------------------------------------
            # Analytical conditional generator
            # ------------------------------------------------

            with torch.no_grad():

                target_rate, target_J = (conditional_jump_target(x=x,z=z,t=t,eps=eps))

            # ------------------------------------------------
            # Neural marginal generator
            # ------------------------------------------------

            predicted_rate, predicted_logits = model(x,t)
            # ------------------------------------------------
            # Generator Matching loss
            # ------------------------------------------------

            loss = generator_matching_loss(predicted_rate,predicted_logits,target_rate,target_J)

            optimizer.zero_grad(set_to_none=True)

            loss.backward()

            torch.nn.utils.clip_grad_norm_(model.parameters(),1.0)

            optimizer.step()

            total_loss += loss.item()

            total_rate += target_rate.mean().item()

            total_pred_rate += predicted_rate.mean().item()

            n_batches += 1

        scheduler.step()

        avg_loss = total_loss / max(n_batches, 1)

        avg_rate = total_rate / max(n_batches, 1)

        avg_pred_rate = total_pred_rate / max(n_batches, 1)

        print(
            f"Epoch {epoch:04d} | "
            f"Loss {avg_loss:.6f} | "
            f"Target rate {avg_rate:.5f} | "
            f"Pred rate {avg_pred_rate:.5f}" , flush=True)

        if epoch % 10 == 0 or epoch == EPOCHS:

            torch.save(
                {
                    "model": model.state_dict(),
                    "epoch": epoch,
                    "config": {
                        "dim": DIM,
                        "n_bins": N_BINS,
                        "bin_limit": BIN_LIMIT,
                        "t_max": T_MAX
                    }
                },
                f"{SAVE_DIR}/model.pt")

    print("Training completed.")


if __name__ == "__main__":
    main()
