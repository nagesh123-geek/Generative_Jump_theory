
import os
import numpy as np
import torch

from generator_matching import (
    JumpGenerator,
    DIM,
    N_BINS,
    BIN_LIMIT,
    T_MAX,
    DEVICE,
    SAVE_DIR
)


# ============================================================
# CONFIGURATION
# ============================================================

N_SAMPLES = 500000
BATCH_SIZE = 4096

N_STEPS = 200

N_TRAJECTORY = 250000


# ============================================================
# DESTINATION GRID
# ============================================================

GRID = torch.linspace(-BIN_LIMIT,BIN_LIMIT,N_BINS,device=DEVICE)


# ============================================================
# PURE JUMP SAMPLING
# ============================================================

@torch.no_grad()
def sample_jump_process(model, n_samples):

    model.eval()

    dt = T_MAX / N_STEPS

    # --------------------------------------------------------
    # Allocate final generated samples
    # --------------------------------------------------------

    generated = np.zeros((n_samples, DIM),dtype=np.float16)

    # --------------------------------------------------------
    # Allocate complete trajectories
    # Shape: (T, N_TRAJECTORY, DIM)
    # --------------------------------------------------------

    saved_trajectory = np.zeros((N_STEPS + 1,N_TRAJECTORY,DIM),dtype=np.float16)

    # --------------------------------------------------------
    # Batch generation
    # --------------------------------------------------------

    for start in range(0,n_samples,BATCH_SIZE):

        B = min(BATCH_SIZE, n_samples - start)

        end = start + B

        # ----------------------------------------------------
        # Initial Gaussian noise
        # ----------------------------------------------------

        x = torch.randn(B,DIM,device=DEVICE)

        # ----------------------------------------------------
        # Determine trajectory samples in current batch
        # ----------------------------------------------------

        trajectory_start = start

        trajectory_end = min(end,N_TRAJECTORY)

        keep = max(0,trajectory_end - trajectory_start)

        # ----------------------------------------------------
        # Save initial state
        # ----------------------------------------------------

        if keep > 0:

            saved_trajectory[0,trajectory_start:trajectory_end] = x[:keep].cpu().numpy()

        # ----------------------------------------------------
        # Jump evolution
        # ----------------------------------------------------

        for step in range(N_STEPS):

            t_value = step * dt

            t = torch.full((B,),t_value,device=DEVICE)

            # Predict jump intensity and destination logits
            rate, logits = model(x,t)

            # Rate clipping
            rate = rate.clamp(min=0.0,max=1e4)

            # ------------------------------------------------
            # Jump event probability
            # ------------------------------------------------

            p_jump = -torch.expm1(-rate * dt)

            event = (torch.rand_like(rate) < p_jump)

            # ------------------------------------------------
            # Destination sampling
            # ------------------------------------------------

            probabilities = torch.softmax(logits, dim=-1)

            destination_indices = torch.multinomial(probabilities.reshape(-1,N_BINS),num_samples=1).reshape(B,DIM)

            destinations = GRID[ destination_indices]

            # ------------------------------------------------
            # Pure jump update
            # ------------------------------------------------

            x = torch.where(event,destinations,x)

            # ------------------------------------------------
            # Save complete trajectories
            # ------------------------------------------------

            if keep > 0:

                saved_trajectory[step + 1,trajectory_start:trajectory_end] = x[:keep].cpu().numpy()

        # ----------------------------------------------------
        # Save final samples from every batch
        # ----------------------------------------------------

        generated[start:end] = x.cpu().numpy()

        print(f"Generated {end}/{n_samples}",flush=True)

    return generated, saved_trajectory


# ============================================================
# MAIN
# ============================================================

def main():

    os.makedirs(SAVE_DIR,exist_ok=True)

    # --------------------------------------------------------
    # Load model
    # --------------------------------------------------------

    model = JumpGenerator().to(DEVICE)

    checkpoint = torch.load(f"{SAVE_DIR}/model.pt",map_location=DEVICE,weights_only=False)

    model.load_state_dict(checkpoint["model"])

    print("Loaded checkpoint:",checkpoint["epoch"])

    # --------------------------------------------------------
    # Generate samples and trajectories
    # --------------------------------------------------------

    generated, trajectory = sample_jump_process(model,N_SAMPLES)

    # --------------------------------------------------------
    # Save final generated samples
    # --------------------------------------------------------

    np.save(f"{SAVE_DIR}/generated_samples.npy",generated)

    # --------------------------------------------------------
    # Save complete trajectories
    # --------------------------------------------------------

    np.save(f"{SAVE_DIR}/jump_trajectories.npy",trajectory)

    # ========================================================
    # SUMMARY
    # ========================================================

    print("\nGeneration completed")

    print("\nFinal generated samples:")
    print(generated.shape)

    print("\nComplete trajectories:")
    print(trajectory.shape)

    print("\nSaved files:")

    print(f"{SAVE_DIR}/generated_samples.npy")

    print(f"{SAVE_DIR}/jump_trajectories.npy")

    print("\nTrajectory information:")
    print("Time points:", N_STEPS + 1)
    print("Trajectory samples:", N_TRAJECTORY)
    print("Dimensions:", DIM)

    print("\nNo normalization or unnormalization performed.")


# ============================================================
# ENTRY POINT
# ============================================================

if __name__ == "__main__":
    main()

