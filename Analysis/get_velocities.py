import os
import numpy as np

# ============================================================
# SETTINGS
# ============================================================

TRAJECTORY_FILES = {
    "DDPM": {
        "path": "../ENHANCE_SAMPLING/TRPCAGE/Diffusion_trpcage/Diffusion/trajectory/diffusion_trajectory_transformer.npy",
        "time_axis": 0
    },

    #"RF": {
    #    "path": "../ENHANCE_SAMPLING/TRPCAGE/Flow_trpcage/trpcage_four_flow_codes/runs/linear_transformer/trajectory_250000.npy",
    #    "time_axis": 0
    #},

    "DTM": {
        "path": "../DTM/dtm_trajectory/samples/50000/batched/dtm_trajectory_50000.npy",
        "time_axis": 1
    },

    "GM": {
        "path": "../generator_matching/trpcage_jump_gm/jump_trajectories.npy",
        "time_axis": 0
    },

    #"LINEAR": {
    #    "path": "runs/linear_transformer/trajectory_250000.npy",
    #    "time_axis": 0
    #},

    #"OPERATOR": {
    #    "path": "runs/operator_transformer/trajectory_250000.npy",
    #    "time_axis": 0
    #},

    #"TRIGONOMETRIC": {
    #    "path": "runs/trigonometric_transformer/trajectory_250000.npy",
    #    "time_axis": 0
    #},

    #"SPHERICAL": {
    #    "path": "runs/spherical_transformer/trajectory_250000.npy",
    #    "time_axis": 0
    #}
}

OUTPUT_DIR = "estimated_velocities"
os.makedirs(OUTPUT_DIR, exist_ok=True)

# ============================================================
# VELOCITY ESTIMATION
# ============================================================

for method, config in TRAJECTORY_FILES.items():

    path = config["path"]
    time_axis = config["time_axis"]

    print(f"\nProcessing {method}", flush=True)

    if not os.path.exists(path):
        print("Missing:", path)
        continue

    trajectory = np.load(path, mmap_mode="r")

    print("Original shape:", trajectory.shape)

    # Move time axis to axis 0
    trajectory = np.moveaxis(trajectory, time_axis, 0)

    n_time, n_samples, n_features = trajectory.shape

    # Normalized time
    time = np.linspace(0.0, 1.0, n_time)

    print("Normalized shape:", trajectory.shape)
    print("Time points:", n_time)

    # Allocate output
    output_path = os.path.join(
        OUTPUT_DIR,
        f"{method.lower()}_velocities.npy"
    )

    velocities = np.lib.format.open_memmap(
        output_path,
        mode="w+",
        dtype=np.float32,
        shape=trajectory.shape
    )

    # Differentiate along time
    for feature in range(n_features):

        velocities[:, :, feature] = np.gradient(
            np.asarray(trajectory[:, :, feature]),
            time,
            axis=0,
            edge_order=2
        )

    velocities.flush()

    print("Velocity shape:", velocities.shape)
    print("Saved:", output_path, flush=True)

    del trajectory, velocities

print("\nAll methods completed.", flush=True)
