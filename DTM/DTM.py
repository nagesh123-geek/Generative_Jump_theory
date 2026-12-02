
# ===============================================================
# Difference Transition Matching (DTM)
# Paper: Transition Matching: Scalable and Flexible
#        Generative Modeling
#        Shaul, Singer, Gat, Lipman (NeurIPS 2025)
#
# Data: trpcage_psi_phi.npy -> (50000, 38)
# Model: Conditional Transformer flow head for difference Y
# Outer generation: discrete Markov transitions
# Inner generation: ODE sampling of Y | x_t, t
# ===============================================================

import os
import time
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torchdiffeq import odeint
import matplotlib.pyplot as plt

# ===============================================================
# Device
# ===============================================================

device = "cuda:7" if torch.cuda.is_available() else "cpu"
print("Using device:", device, flush=True)

# ===============================================================
# Hyperparameters
# ===============================================================

#DATA_PATH = "../ENHANCE_SAMPLING/TRPCAGE/Flow_trpcage/trpcage_psi_phi.npy"
DATA_PATH = "../ENHANCE_SAMPLING/ALPHASYN/DIFFUSION/asyn_50.npy"
#DATA_PATH ="../ENHANCE_SAMPLING/threeWell/threewell_data_downsampled.npy"

BATCH_SIZE = 10000
DATA_DIM = 60
HIDDEN_DIM = 256
EPOCHS = 50000
LR = 5e-5
DROPOUT = 0.2

NUM_LAYERS = 6
NUM_HEADS = 8

# Number of discrete DTM transitions
TM_STEPS = 200

# Number of time points for each inner transition ODE
ODE_STEPS = 200

SAVE_EVERY = 1000
SAMPLE_EVERY = 5000
NUM_SAMPLES = 1024

SAVE_DIR = "dtm_asyn/models"
SAMPLE_DIR = "dtm_asyn/samples"
LOSS_FILE = "dtm_asyn/loss_log.txt"

os.makedirs(SAVE_DIR, exist_ok=True)
os.makedirs(SAMPLE_DIR, exist_ok=True)

torch.manual_seed(42)
np.random.seed(42)


# ===============================================================
# Time embedding
# ===============================================================

class TimeEmbedding(nn.Module):
    def __init__(self, dim):
        super().__init__()

        self.net = nn.Sequential(
            nn.Linear(1, dim),
            nn.SiLU(),
            nn.Linear(dim, dim),
            nn.SiLU()
        )

    def forward(self, t):
        return self.net(t.reshape(-1, 1).float())


# ===============================================================
# DTM conditional flow head
#
# Learns the distribution:
#       p_theta(Y | x_t, t)
#
# Flow-matching velocity:
#       u_theta(y_s, s | x_t, t)
#
# y_s: noisy/interpolated difference latent
# x_t: current DTM state
# s: inner flow-matching time
# t: outer discrete transition index, normalized to [0,1]
# ===============================================================

class DTMTransformer(nn.Module):

    def __init__(
        self,
        data_dim=38,
        hidden_dim=256,
        num_layers=6,
        num_heads=8,
        dropout=0.2
    ):
        super().__init__()

        self.y_proj = nn.Linear(data_dim, hidden_dim)
        self.x_proj = nn.Linear(data_dim, hidden_dim)

        self.inner_time_embed = TimeEmbedding(hidden_dim)
        self.outer_time_embed = TimeEmbedding(hidden_dim)

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=hidden_dim,
            nhead=num_heads,
            dim_feedforward=4 * hidden_dim,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True
        )

        self.encoder = nn.TransformerEncoder(
            encoder_layer,
            num_layers=num_layers
        )

        self.output_proj = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, data_dim)
        )

    def forward(self, y_s, s, x_t, t):

        # Difference latent and current state
        h = (
            self.y_proj(y_s)
            + self.x_proj(x_t)
            + self.inner_time_embed(s)
            + self.outer_time_embed(t)
        )

        # Same single-token Transformer convention
        # as the original 38-dimensional architecture.
        h = h.unsqueeze(1)
        h = self.encoder(h)
        h = h.squeeze(1)

        # Predict velocity in the difference-latent space
        return self.output_proj(h)


# ===============================================================
# DTM training loss
#
# x_K ~ data
# x_0 ~ N(0,I)
# t ~ Uniform({0,...,K-1})
#
# x_t = (1 - t/K)*x_0 + (t/K)*x_K
# Y   = x_K - x_0
#
# Learn p_theta(Y | x_t,t) using conditional FM.
# ===============================================================

def dtm_loss(model, x_data, tm_steps=TM_STEPS):

    batch_size = x_data.shape[0]

    # Source and target of the supervising process
    x0 = torch.randn_like(x_data)
    xK = x_data

    # Discrete outer transition index: 0,...,K-1
    step = torch.randint(
        low=0,
        high=tm_steps,
        size=(batch_size,),
        device=x_data.device
    )

    t = step.float() / tm_steps
    t_col = t[:, None]

    # State of the supervising linear process
    x_t = (1.0 - t_col) * x0 + t_col * xK

    # DTM difference latent
    y = xK - x0

    # Inner flow matching: sample latent base noise
    z = torch.randn_like(y)
    s = torch.rand(batch_size, device=x_data.device)

    s_col = s[:, None]

    y_s = (1.0 - s_col) * z + s_col * y

    # Conditional FM target in difference-latent space
    target_velocity = y - z

    pred_velocity = model(
        y_s=y_s,
        s=s,
        x_t=x_t,
        t=t
    )

    return F.mse_loss(pred_velocity, target_velocity)


# ===============================================================
# Sample one difference Y ~ p_theta(Y | x_t, t)
#
# Integrate the INNER ODE:
#       dy_s/ds = u_theta(y_s,s | x_t,t)
#
# from s=0 to s=1, starting from Gaussian noise.
# ===============================================================

class DifferenceODE(nn.Module):

    def __init__(self, model, x_t, t):
        super().__init__()
        self.model = model
        self.x_t = x_t
        self.t = t

    def forward(self, s, y_s):

        s_batch = s.expand(y_s.shape[0])

        return self.model(
            y_s=y_s,
            s=s_batch,
            x_t=self.x_t,
            t=self.t
        )


@torch.no_grad()
def sample_difference(
    model,
    x_t,
    step,
    tm_steps=TM_STEPS,
    ode_steps=ODE_STEPS
):

    batch_size = x_t.shape[0]

    # Normalize the outer discrete step
    t = torch.full(
        (batch_size,),
        float(step) / tm_steps,
        device=x_t.device
    )

    # Base distribution for the difference latent
    y0 = torch.randn_like(x_t)

    s_eval = torch.linspace(
        0.0, 1.0, ode_steps, device=x_t.device
    )

    ode_func = DifferenceODE(model, x_t, t)

    # Solve the inner conditional flow-matching ODE
    trajectory = odeint(
        ode_func,
        y0,
        s_eval,
        method="dopri5",
        rtol=1e-4,
        atol=1e-4
    )

    return trajectory[-1]


# ===============================================================
# DTM sampling: discrete Markov chain
#
# x_{t+1} = x_t + Y_t/K
# Y_t ~ p_theta(Y | x_t,t)
#
# No single global velocity ODE from noise to data.
# Each outer step samples a fresh stochastic difference.
# ===============================================================

@torch.no_grad()
def sample_dtm(
    model,
    n_samples=1024,
    tm_steps=TM_STEPS,
    ode_steps=ODE_STEPS
):

    model.eval()

    # Start from source distribution
    x = torch.randn(
        n_samples, DATA_DIM, device=device
    )

    for step in range(tm_steps):

        # Sample difference conditioned on current state
        y = sample_difference(
            model=model,
            x_t=x,
            step=step,
            tm_steps=tm_steps,
            ode_steps=ode_steps
        )

        # DTM discrete transition
        x = x + y / tm_steps

    return x.cpu().numpy()


# ===============================================================
# Load data
# ===============================================================

data = np.load(DATA_PATH).astype(np.float32)
data = data[:, :60]
print("Loaded full data but selected first 2 columns of data ",data.shape , flush=True)

assert data.ndim == 2 and data.shape[1] == DATA_DIM, (
    f"Expected shape (N, {DATA_DIM}), got {data.shape}"
)

print("Loaded data:", data.shape, flush=True)

# Standardize features so the Gaussian source scale is sensible.
# Save these statistics for inverse transformation at sampling.
#data_mean = data.mean(axis=0, keepdims=True)
#data_std = data.std(axis=0, keepdims=True)
#data_std = np.maximum(data_std, 1e-6)

data_normalized = data  #- data_mean) / data_std

data_tensor = torch.from_numpy(data_normalized)

loader = torch.utils.data.DataLoader(
    torch.utils.data.TensorDataset(data_tensor),
    batch_size=BATCH_SIZE,
    shuffle=True,
    drop_last=False,
    num_workers=0
)


# ===============================================================
# Model and optimizer
# ===============================================================

model = DTMTransformer(
    data_dim=DATA_DIM,
    hidden_dim=HIDDEN_DIM,
    num_layers=NUM_LAYERS,
    num_heads=NUM_HEADS,
    dropout=DROPOUT
).to(device)

optimizer = torch.optim.AdamW(
    model.parameters(),
    lr=LR,
    weight_decay=1e-4
)

print(
    "Trainable parameters:",
    sum(p.numel() for p in model.parameters()
        if p.requires_grad),
    flush=True
)


# ===============================================================
# Training
# ===============================================================

print("\n=== DTM TRAINING STARTED ===", flush=True)

start_time = time.time()
loss_log = []

for epoch in range(1, EPOCHS + 1):

    model.train()

    epoch_loss = 0.0
    num_batches = 0

    for (x_cpu,) in loader:

        x_data = x_cpu.to(device)

        optimizer.zero_grad(set_to_none=True)

        loss = dtm_loss(
            model,
            x_data,
            tm_steps=TM_STEPS
        )

        loss.backward()

        torch.nn.utils.clip_grad_norm_(
            model.parameters(),
            max_norm=1.0
        )

        optimizer.step()

        epoch_loss += loss.item()
        num_batches += 1

    avg_loss = epoch_loss / num_batches
    loss_log.append(avg_loss)

    print(
        f"Epoch {epoch:05d}/{EPOCHS} | "
        f"DTM Loss: {avg_loss:.6f}",
        flush=True
    )

    # Log loss every epoch
    np.savetxt(
        LOSS_FILE,
        np.asarray(loss_log, dtype=np.float32),
        fmt="%.8f"
    )

    # -----------------------------------------------------------
    # Save checkpoint every 1000 epochs
    # -----------------------------------------------------------

    if epoch % SAVE_EVERY == 0:

        model_path = os.path.join(
            SAVE_DIR,
            f"dtm_epoch_{epoch:05d}.pt"
        )

        torch.save(
            {
                "model": model.state_dict(),
                "optimizer": optimizer.state_dict(),
                "epoch": epoch,
                "tm_steps": TM_STEPS,
                #"data_mean": data_mean,
                #"data_std": data_std,
                "loss": avg_loss
            },
            model_path
        )

        print("Saved model:", model_path, flush=True)

    # -----------------------------------------------------------
    # Generate samples every 5000 epochs
    # -----------------------------------------------------------

    if epoch % SAMPLE_EVERY == 0:

        model.eval()

        samples_norm = sample_dtm(
            model,
            n_samples=NUM_SAMPLES,
            tm_steps=TM_STEPS,
            ode_steps=ODE_STEPS
        )

        # Convert back to original feature units
        samples = samples_norm # * data_std + data_mean

        sample_path = os.path.join(
            SAMPLE_DIR,
            f"dtm_samples_epoch_{epoch:05d}.npy"
        )

        np.save(sample_path, samples)

        # Plot generated vs. training data
        plt.figure(figsize=(7, 7))

        plt.scatter(
            data[:, 0],
            data[:, 1],
            s=3,
            alpha=0.15,
            label="Training data"
        )

        plt.scatter(
            samples[:, 0],
            samples[:, 1],
            s=5,
            alpha=0.6,
            label="DTM samples"
        )

        plt.xlabel("Dimension 1")
        plt.ylabel("Dimension 2")
        plt.title(
            f"Difference Transition Matching: Epoch {epoch}"
        )
        plt.legend()
        plt.grid(True)
        plt.tight_layout()

        plot_path = os.path.join(
            SAMPLE_DIR,
            f"dtm_samples_epoch_{epoch:05d}.png"
        )

        plt.savefig(plot_path, dpi=200)
        plt.close()

        print("Saved samples and plot.", flush=True)


# ===============================================================
# Save final checkpoint
# ===============================================================

final_path = os.path.join(
    SAVE_DIR,
    "dtm_final.pt"
)

torch.save(
    {
        "model": model.state_dict(),
        "optimizer": optimizer.state_dict(),
        "epoch": EPOCHS,
        "tm_steps": TM_STEPS,
        #"data_mean": data_mean,
        #"data_std": data_std,
        "loss": loss_log[-1]
    },
    final_path
)

total_time = time.time() - start_time

print("\n=== DTM TRAINING COMPLETE ===", flush=True)
print(f"Total time: {total_time / 60:.2f} minutes")
print("Final checkpoint:", final_path)


# ===============================================================
# Generate samples after training
# ===============================================================

"""
checkpoint = torch.load(
    "dtm/models/dtm_final.pt",
    map_location=device
)

model = DTMTransformer(
    data_dim=DATA_DIM,
    hidden_dim=HIDDEN_DIM,
    num_layers=NUM_LAYERS,
    num_heads=NUM_HEADS,
    dropout=DROPOUT
).to(device)

model.load_state_dict(checkpoint["model"])
model.eval()

TM_STEPS = checkpoint["tm_steps"]
data_mean = checkpoint["data_mean"]
data_std = checkpoint["data_std"]

samples_norm = sample_dtm(
    model,
    n_samples=5000,
    tm_steps=TM_STEPS,
    ode_steps=ODE_STEPS
)

samples = samples_norm * data_std + data_mean

np.save("dtm/samples/final_samples.npy", samples)
"""

