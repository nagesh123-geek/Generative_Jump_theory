import os
import time
import numpy as np
import torch
import torch.nn as nn
from torchdiffeq import odeint


# ===============================================================
# Configuration
# ===============================================================

device = "cuda" if torch.cuda.is_available() else "cpu"
print("Using device:", device, flush=True)

DATA_DIM = 38
HIDDEN_DIM = 256
NUM_LAYERS = 6
NUM_HEADS = 8
DROPOUT = 0.2

TM_STEPS = 200
ODE_STEPS = 10

NUM_SAMPLES = 500000
BATCH_SIZE = 4096
NUM_PREVIEW = 10

CHECKPOINT_PATH = "dtm_trpcage/models/dtm_epoch_50000.pt"

OUTPUT_DIR = "dtm/samples/50000/batched"

os.makedirs(OUTPUT_DIR, exist_ok=True)

# Output files
OUTPUT_PATH = os.path.join(
    OUTPUT_DIR, "dtm_samples_50000.npy"
)

TRAJECTORY_PATH = os.path.join(
    OUTPUT_DIR, "dtm_trajectory_50000.npy"
)

PREVIEW_PATH = os.path.join(
    OUTPUT_DIR, "dtm_samples_first10.npy"
)

TIME_SUMMARY_PATH = os.path.join(
    OUTPUT_DIR, "sampling_time_summary.txt"
)

torch.manual_seed(42)
np.random.seed(42)

if torch.cuda.is_available():
    torch.cuda.manual_seed_all(42)


# ===============================================================
# Time Embedding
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
# DTM Transformer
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

        h = (
            self.y_proj(y_s)
            + self.x_proj(x_t)
            + self.inner_time_embed(s)
            + self.outer_time_embed(t)
        )

        h = h.unsqueeze(1)

        h = self.encoder(h)

        h = h.squeeze(1)

        return self.output_proj(h)


# ===============================================================
# Conditional Difference ODE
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


# ===============================================================
# Sample Difference Using Inner ODE
# ===============================================================

@torch.no_grad()
def sample_difference(
    model,
    x_t,
    step,
    tm_steps,
    ode_steps
):

    batch_size = x_t.shape[0]

    t = torch.full(
        (batch_size,),
        float(step) / tm_steps,
        device=x_t.device
    )

    y0 = torch.randn_like(x_t)

    s_eval = torch.linspace(
        0.0,
        1.0,
        ode_steps,
        device=x_t.device
    )

    ode_func = DifferenceODE(
        model=model,
        x_t=x_t,
        t=t
    )

    trajectory = odeint(
        ode_func,
        y0,
        s_eval,
        method="euler"
    )

    return trajectory[-1]


# ===============================================================
# DTM Sampling With Complete Outer Trajectory
# ===============================================================

@torch.no_grad()
def sample_dtm(
    model,
    n_samples,
    tm_steps,
    ode_steps
):

    model.eval()

    # Initial outer Gaussian noise
    x = torch.randn(
        n_samples,
        DATA_DIM,
        device=device
    )

    # CPU trajectory for this batch
    # Shape: (n_samples, tm_steps + 1, DATA_DIM)

    trajectory = np.empty(
        (n_samples, tm_steps + 1, DATA_DIM),
        dtype=np.float32
    )

    # Save initial Gaussian noise: t = 0
    trajectory[:, 0, :] = x.cpu().numpy()

    # Outer evolution
    for step in range(tm_steps):

        y = sample_difference(
            model=model,
            x_t=x,
            step=step,
            tm_steps=tm_steps,
            ode_steps=ode_steps
        )

        # Outer transition
        x = x + y / tm_steps

        # Save state after every outer transition
        trajectory[:, step + 1, :] = x.cpu().numpy()

    return trajectory


# ===============================================================
# Load Trained Checkpoint
# ===============================================================

print("\nLoading trained DTM model...", flush=True)

checkpoint = torch.load(
    CHECKPOINT_PATH,
    map_location=device,
    weights_only=False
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

TM_STEPS = checkpoint.get("tm_steps", TM_STEPS)

print("Checkpoint loaded:", CHECKPOINT_PATH, flush=True)
print("Device:", device, flush=True)
print("TM steps:", TM_STEPS, flush=True)
print("ODE steps:", ODE_STEPS, flush=True)
print("Total samples:", NUM_SAMPLES, flush=True)
print("Batch size:", BATCH_SIZE, flush=True)


# ===============================================================
# Create Memory-Mapped Output Arrays
# ===============================================================

print("\nInitializing output files...", flush=True)

# Complete trajectory:
# (NUM_SAMPLES, TM_STEPS + 1, DATA_DIM)

trajectory_mm = np.lib.format.open_memmap(
    TRAJECTORY_PATH,
    mode="w+",
    dtype=np.float32,
    shape=(
        NUM_SAMPLES,
        TM_STEPS + 1,
        DATA_DIM
    )
)

# Final generated samples:
# (NUM_SAMPLES, DATA_DIM)

samples_mm = np.lib.format.open_memmap(
    OUTPUT_PATH,
    mode="w+",
    dtype=np.float32,
    shape=(
        NUM_SAMPLES,
        DATA_DIM
    )
)


# ===============================================================
# Batched Sampling and Timing
# ===============================================================

batch_times = []

total_generated = 0
batch_num = 0

if device == "cuda":
    torch.cuda.synchronize()

start_time = time.perf_counter()

print("\n========== SAMPLING STARTED ==========", flush=True)

while total_generated < NUM_SAMPLES:

    current_batch_size = min(
        BATCH_SIZE,
        NUM_SAMPLES - total_generated
    )

    batch_num += 1

    if device == "cuda":
        torch.cuda.synchronize()

    batch_start = time.perf_counter()

    # Generate complete trajectory for this batch
    trajectory_batch = sample_dtm(
        model=model,
        n_samples=current_batch_size,
        tm_steps=TM_STEPS,
        ode_steps=ODE_STEPS
    )

    if device == "cuda":
        torch.cuda.synchronize()

    batch_time = time.perf_counter() - batch_start

    batch_times.append(batch_time)

    # ===========================================================
    # Save Complete Trajectory
    # ===========================================================

    start_idx = total_generated
    end_idx = total_generated + current_batch_size

    trajectory_mm[start_idx:end_idx] = trajectory_batch

    # ===========================================================
    # Save Final Samples
    # ===========================================================

    final_samples = trajectory_batch[:, -1, :]

    samples_mm[start_idx:end_idx] = final_samples

    total_generated += current_batch_size

    print(
        f"Batch {batch_num} | "
        f"Generated: {total_generated}/{NUM_SAMPLES} | "
        f"Batch size: {current_batch_size} | "
        f"Time: {batch_time:.2f} seconds",
        flush=True
    )

    # Release batch memory
    del trajectory_batch
    del final_samples


# ===============================================================
# Flush Memory-Mapped Arrays
# ===============================================================

trajectory_mm.flush()
samples_mm.flush()

if device == "cuda":
    torch.cuda.synchronize()

total_time = time.perf_counter() - start_time


# ===============================================================
# Save First 10 Final Samples
# ===============================================================

preview_samples = np.asarray(
    samples_mm[:NUM_PREVIEW]
).copy()

np.save(
    PREVIEW_PATH,
    preview_samples
)

print("\nSampling completed.", flush=True)

print("Trajectory shape:", trajectory_mm.shape, flush=True)
print("Final samples shape:", samples_mm.shape, flush=True)

print("Saved trajectory:", TRAJECTORY_PATH, flush=True)
print("Saved final samples:", OUTPUT_PATH, flush=True)
print("Saved preview:", PREVIEW_PATH, flush=True)


# ===============================================================
# Sampling Time Summary
# ===============================================================

avg_batch_time = float(np.mean(batch_times))
min_batch_time = float(np.min(batch_times))
max_batch_time = float(np.max(batch_times))

avg_sample_time = total_time / NUM_SAMPLES

throughput = NUM_SAMPLES / total_time

trajectory_size_gb = (
    NUM_SAMPLES
    * (TM_STEPS + 1)
    * DATA_DIM
    * np.dtype(np.float32).itemsize
    / 1e9
)

summary = f"""
=======================================================
             DTM SAMPLING TIME SUMMARY
=======================================================

Checkpoint:
{CHECKPOINT_PATH}

Device:
{device}

-------------------- Configuration --------------------

Total samples requested: {NUM_SAMPLES}
Total samples generated: {total_generated}

Data dimension: {DATA_DIM}

Batch size: {BATCH_SIZE}
Number of batches: {batch_num}

Outer transition steps: {TM_STEPS}
Inner ODE evaluation points: {ODE_STEPS}

Trajectory time points: {TM_STEPS + 1}

Data type: float32

-------------------- Timing ---------------------------

Total sampling time: {total_time:.4f} seconds

Total sampling time: {total_time / 60:.4f} minutes

Total sampling time: {total_time / 3600:.6f} hours

Average batch time: {avg_batch_time:.4f} seconds

Minimum batch time: {min_batch_time:.4f} seconds

Maximum batch time: {max_batch_time:.4f} seconds

Average time per sample: {avg_sample_time:.8f} seconds

Sampling throughput: {throughput:.2f} samples/second

-------------------- Storage --------------------------

Trajectory shape:
{trajectory_mm.shape}

Final samples shape:
{samples_mm.shape}

Estimated trajectory size:
{trajectory_size_gb:.3f} GB

-------------------- Output ---------------------------

Complete trajectory:
{TRAJECTORY_PATH}

Final generated samples:
{OUTPUT_PATH}

First 10 samples:
{PREVIEW_PATH}

Time summary:
{TIME_SUMMARY_PATH}

=======================================================
"""

print(summary, flush=True)

with open(TIME_SUMMARY_PATH, "w") as f:
    f.write(summary)

print("Time summary saved:", TIME_SUMMARY_PATH, flush=True)

print("\n========== SAMPLING COMPLETE ==========", flush=True)
