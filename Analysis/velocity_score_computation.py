
import os
import numpy as np
import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt

from scipy.interpolate import RegularGridInterpolator
from matplotlib.colors import Normalize
from matplotlib.cm import ScalarMappable


# ============================================================
# CONFIGURATION
# ============================================================

DENSITY_DIR = "velocity_score_kl_analysis"

OUTPUT_DIR = "velocity_score_dynamics"

MODELS = ["DDPM", "RF", "DTM", "GM"]

N_PAIRS = 19

N_SAMPLES = 250000

DPI = 600

EPS = 1e-12

os.makedirs(OUTPUT_DIR, exist_ok=True)


# ============================================================
# TRAJECTORY FILES
# ============================================================

TRAJECTORY_FILES = {

    "DDPM":
    "../ENHANCE_SAMPLING/TRPCAGE/Diffusion_trpcage/"
    "Diffusion/trajectory/diffusion_trajectory_transformer.npy",

    "RF":
    "../ENHANCE_SAMPLING/TRPCAGE/Flow_trpcage/"
    "trpcage_four_flow_codes/runs/linear_transformer/"
    "trajectory_250000.npy",

    "DTM":
    "../DTM/dtm_trajectory/samples/50000/batched/"
    "dtm_trajectory_50000.npy",

    "GM":
    "../generator_matching/trpcage_jump_gm/"
    "jump_trajectories.npy"

}


# ============================================================
# VELOCITY FILES
# ============================================================

VELOCITY_FILES = {

    "DDPM":
    "estimated_velocities/"
    "ddpm_velocities.npy",

    "RF":
    "../ENHANCE_SAMPLING/TRPCAGE/Flow_trpcage/"
    "trpcage_four_flow_codes/runs/linear_transformer/"
    "estimated_velocities.npy",

    "DTM":
    "estimated_velocities/dtm_velocities.npy",

    "GM":
    "estimated_velocities/gm_velocities.npy"

}


# ============================================================
# TIME FILES
# ============================================================

# Set a path if a model has an actual saved time array.
# Otherwise, normalized time [0,1] is generated.

TIME_FILES = {

    "DDPM": None,
    "RF": None,
    "DTM": None,
    "GM": None

}


# ============================================================
# PUBLICATION STYLE
# ============================================================

plt.rcParams.update({

    "font.family": "serif",
    "font.serif": ["Times New Roman", "DejaVu Serif"],

    "font.size": 14,
    "font.weight": "bold",

    "axes.labelweight": "bold",
    "axes.titleweight": "bold",

    "axes.linewidth": 2.5,

    "xtick.major.width": 2.5,
    "ytick.major.width": 2.5,

    "xtick.major.size": 8,
    "ytick.major.size": 8,

    "figure.facecolor": "white",
    "axes.facecolor": "white",
    "savefig.facecolor": "white"

})


# ============================================================
# LOAD DYNAMICS
# ============================================================

def load_dynamics(model):

    trajectory_path = TRAJECTORY_FILES[model]
    velocity_path = VELOCITY_FILES[model]

    print(f"\nLoading {model}")

    for path in [trajectory_path, velocity_path]:

        if not os.path.exists(path):
            raise FileNotFoundError(path)

    trajectory = np.load(
        trajectory_path,
        mmap_mode="r"
    )

    velocity = np.load(
        velocity_path,
        mmap_mode="r"
    )

    print("Original trajectory:", trajectory.shape)
    print("Original velocity:", velocity.shape)

    # --------------------------------------------------------
    # VALIDATE DIMENSIONS
    # --------------------------------------------------------

    if trajectory.ndim != 3:
        raise ValueError(
            f"{model}: Expected 3D trajectory, got {trajectory.shape}"
        )

    if velocity.ndim != 3:
        raise ValueError(
            f"{model}: Expected 3D velocity, got {velocity.shape}"
        )

    # --------------------------------------------------------
    # STANDARDIZE TO (T,N,D)
    # --------------------------------------------------------

    if trajectory.shape[:2] != velocity.shape[:2]:

        if velocity.shape[:2] == (
            trajectory.shape[1],
            trajectory.shape[0]
        ):

            velocity = velocity.transpose(1, 0, 2)

        elif trajectory.shape[:2] == (
            velocity.shape[1],
            velocity.shape[0]
        ):

            trajectory = trajectory.transpose(1, 0, 2)

        else:

            raise ValueError(
                f"{model}: Incompatible shapes: "
                f"{trajectory.shape} vs {velocity.shape}"
            )

    # --------------------------------------------------------
    # FINAL VALIDATION
    # --------------------------------------------------------

    if trajectory.shape != velocity.shape:

        raise ValueError(
            f"{model}: Shape mismatch: "
            f"{trajectory.shape} vs {velocity.shape}"
        )

    if trajectory.shape[2] != 38:

        raise ValueError(
            f"{model}: Expected 38 dimensions, "
            f"got {trajectory.shape[2]}"
        )

    # --------------------------------------------------------
    # GENERATE NORMALIZED TIME
    # --------------------------------------------------------

    T = trajectory.shape[0]

    time = np.linspace(0.0, 1.0, T)

    # --------------------------------------------------------
    # PRINT INFORMATION
    # --------------------------------------------------------

    print(f"Standardized trajectory: {trajectory.shape}")
    print(f"Standardized velocity:   {velocity.shape}")
    print(f"Time:                    {time.shape}")
    print(f"Time range:              [{time[0]:.3f}, {time[-1]:.3f}]")

    return trajectory, velocity, time


# ============================================================
# CALCULATE SPATIAL SCORE DIFFERENCE
# ============================================================

def calculate_score_difference(
    p_t,
    p_ref,
    x_axis,
    y_axis
):

    log_pt = np.log(np.maximum(p_t, EPS))

    log_pref = np.log(np.maximum(p_ref, EPS))

    grad_pt_x, grad_pt_y = np.gradient(
        log_pt,
        x_axis,
        y_axis,
        edge_order=2
    )

    grad_pref_x, grad_pref_y = np.gradient(
        log_pref,
        x_axis,
        y_axis,
        edge_order=2
    )

    delta_s_x = grad_pt_x - grad_pref_x

    delta_s_y = grad_pt_y - grad_pref_y

    return delta_s_x, delta_s_y


# ============================================================
# INTERPOLATE SCORE
# ============================================================

def interpolate_score(
    delta_s_x,
    delta_s_y,
    x_axis,
    y_axis,
    positions
):

    x = np.clip(
        positions[:, 0],
        x_axis[0],
        x_axis[-1]
    )

    y = np.clip(
        positions[:, 1],
        y_axis[0],
        y_axis[-1]
    )

    points = np.column_stack([x, y])

    interp_x = RegularGridInterpolator(
        (x_axis, y_axis),
        delta_s_x,
        bounds_error=False,
        fill_value=None
    )

    interp_y = RegularGridInterpolator(
        (x_axis, y_axis),
        delta_s_y,
        bounds_error=False,
        fill_value=None
    )

    score_x = interp_x(points)

    score_y = interp_y(points)

    return score_x, score_y


# ============================================================
# ANALYZE ONE PAIR
# ============================================================

def analyze_pair(
    model,
    pair,
    trajectory,
    velocity,
    time
):

    density_path = os.path.join(
        DENSITY_DIR,
        model,
        f"pair_{pair:02d}",
        "velocity_score_kl_analysis.npz"
    )

    if not os.path.exists(density_path):

        print(f"Missing density file: {density_path}")

        return None

    data = np.load(density_path)

    p_t_all = data["p_t"]

    p_ref = data["p_ref"]

    x_axis = data["x_axis"]

    y_axis = data["y_axis"]

    dimensions = data["psi_phi_dimensions"]

    dim_x = int(dimensions[0])

    dim_y = int(dimensions[1])

    T = len(time)

    if len(p_t_all) != T:

        raise ValueError(
            f"{model}, pair {pair}: Density time dimension "
            f"{len(p_t_all)} != trajectory time dimension {T}"
        )

    results = {

        "time": time.copy(),

        "v_psi": np.zeros(T),
        "v_phi": np.zeros(T),

        "ds_psi": np.zeros(T),
        "ds_phi": np.zeros(T),

        "vpsi_dspsi": np.zeros(T),
        "vphi_dsphi": np.zeros(T),

        "velocity_score_dot": np.zeros(T),

        "mean_abs_velocity": np.zeros(T),
        "mean_abs_score": np.zeros(T),

        "velocity_rms": np.zeros(T),
        "score_rms": np.zeros(T),

        "psi_dimension": dim_x,
        "phi_dimension": dim_y

    }

    # --------------------------------------------------------
    # TIME LOOP
    # --------------------------------------------------------

    for t in range(T):

        p_t = p_t_all[t]

        delta_s_x, delta_s_y = calculate_score_difference(
            p_t,
            p_ref,
            x_axis,
            y_axis
        )

        positions = np.column_stack([

            trajectory[t, :, dim_x],

            trajectory[t, :, dim_y]

        ])

        v_x = np.asarray(
            velocity[t, :, dim_x]
        )

        v_y = np.asarray(
            velocity[t, :, dim_y]
        )

        ds_x, ds_y = interpolate_score(
            delta_s_x,
            delta_s_y,
            x_axis,
            y_axis,
            positions
        )

        # Mean velocity

        results["v_psi"][t] = np.mean(v_x)

        results["v_phi"][t] = np.mean(v_y)

        # Mean score difference

        results["ds_psi"][t] = np.mean(ds_x)

        results["ds_phi"][t] = np.mean(ds_y)

        # Velocity-score contributions

        contribution_x = v_x * ds_x

        contribution_y = v_y * ds_y

        results["vpsi_dspsi"][t] = np.mean(
            contribution_x
        )

        results["vphi_dsphi"][t] = np.mean(
            contribution_y
        )

        results["velocity_score_dot"][t] = np.mean(
            contribution_x + contribution_y
        )

        # Magnitudes

        velocity_magnitude = np.sqrt(
            v_x**2 + v_y**2
        )

        score_magnitude = np.sqrt(
            ds_x**2 + ds_y**2
        )

        results["mean_abs_velocity"][t] = np.mean(
            velocity_magnitude
        )

        results["mean_abs_score"][t] = np.mean(
            score_magnitude
        )

        results["velocity_rms"][t] = np.sqrt(
            np.mean(velocity_magnitude**2)
        )

        results["score_rms"][t] = np.sqrt(
            np.mean(score_magnitude**2)
        )

        if t % 25 == 0:

            print(
                f"    {model} | Pair {pair:02d} | "
                f"t={time[t]:.3f} | "
                f"<v.ds>="
                f"{results['velocity_score_dot'][t]:.6f}"
            )

    data.close()

    return results


# ============================================================
# COLOR MAP
# ============================================================

cmap = plt.cm.turbo

norm = Normalize(
    vmin=1,
    vmax=N_PAIRS
)


# ============================================================
# PLOT ALL PAIRS
# ============================================================

def plot_model(model, all_results):

    output_model = os.path.join(
        OUTPUT_DIR,
        model
    )

    os.makedirs(output_model, exist_ok=True)

    quantities = [

        ("v_psi", r"$\langle v_\psi\rangle$", "Velocity"),

        ("v_phi", r"$\langle v_\phi\rangle$", "Velocity"),

        ("ds_psi", r"$\langle\Delta s_\psi\rangle$",
         "Score difference"),

        ("ds_phi", r"$\langle\Delta s_\phi\rangle$",
         "Score difference"),

        ("velocity_score_dot",
         r"$\langle\mathbf v\cdot\Delta\mathbf s\rangle$",
         "Velocity-score contribution")

    ]

    fig, axes = plt.subplots(
        3,
        2,
        figsize=(17, 15),
        sharex=True
    )

    axes = axes.flatten()

    for idx, (key, ylabel, title) in enumerate(quantities):

        ax = axes[idx]

        for pair in range(1, N_PAIRS + 1):

            if pair not in all_results:
                continue

            result = all_results[pair]

            color = cmap(norm(pair))

            ax.plot(
                result["time"],
                result[key],
                color=color,
                linewidth=2.0,
                alpha=0.9
            )

        ax.set_ylabel(
            ylabel,
            fontsize=16,
            fontweight="bold"
        )

        ax.set_title(
            title,
            fontsize=18,
            fontweight="bold"
        )

        ax.tick_params(
            labelsize=13,
            width=2,
            length=7
        )

        for spine in ax.spines.values():
            spine.set_linewidth(2.2)

        ax.grid(False)

    axes[-1].axis("off")

    for ax in axes[:-1]:

        ax.set_xlabel(
            "Normalized time",
            fontsize=16,
            fontweight="bold"
        )

        for label in ax.get_xticklabels() + ax.get_yticklabels():
            label.set_fontweight("bold")

    scalar_map = ScalarMappable(
        norm=norm,
        cmap=cmap
    )

    cbar = fig.colorbar(
        scalar_map,
        ax=axes[:-1],
        fraction=0.025,
        pad=0.025
    )

    cbar.set_label(
        "ψ–φ Pair",
        fontsize=16,
        fontweight="bold"
    )

    cbar.set_ticks(
        np.arange(1, N_PAIRS + 1)
    )

    cbar.set_ticklabels(
        [f"{i:02d}" for i in range(1, N_PAIRS + 1)]
    )

    cbar.ax.tick_params(
        labelsize=11,
        width=2
    )

    for label in cbar.ax.get_yticklabels():
        label.set_fontweight("bold")

    fig.suptitle(
        f"{model}: Velocity and Score Dynamics",
        fontsize=23,
        fontweight="bold",
        y=0.99
    )

    plt.tight_layout(
        rect=[0, 0, 0.94, 0.96]
    )

    fig.savefig(
        os.path.join(
            output_model,
            f"{model}_velocity_score_dynamics.png"
        ),
        dpi=DPI,
        bbox_inches="tight"
    )

    fig.savefig(
        os.path.join(
            output_model,
            f"{model}_velocity_score_dynamics.pdf"
        ),
        bbox_inches="tight"
    )

    plt.close(fig)


# ============================================================
# MAIN
# ============================================================

for model in MODELS:

    print("\n" + "=" * 75)
    print(f"MODEL: {model}")
    print("=" * 75)

    trajectory, velocity, time = load_dynamics(model)

    all_results = {}

    # --------------------------------------------------------
    # ALL 19 PAIRS
    # --------------------------------------------------------

    for pair in range(1, N_PAIRS + 1):

        print(f"\nAnalyzing pair {pair:02d}")

        result = analyze_pair(
            model,
            pair,
            trajectory,
            velocity,
            time
        )

        if result is None:
            continue

        all_results[pair] = result

        # Save individual pair

        pair_dir = os.path.join(
            OUTPUT_DIR,
            model,
            f"pair_{pair:02d}"
        )

        os.makedirs(pair_dir, exist_ok=True)

        np.savez_compressed(
            os.path.join(
                pair_dir,
                "velocity_score_dynamics.npz"
            ),
            **result
        )

    # --------------------------------------------------------
    # SAVE COMBINED DATA
    # --------------------------------------------------------

    if len(all_results) > 0:

        combined = {}

        for pair, result in all_results.items():

            for key, value in result.items():

                combined[
                    f"pair_{pair:02d}_{key}"
                ] = value

        combined_path = os.path.join(
            OUTPUT_DIR,
            model,
            f"{model}_all_pairs_velocity_score.npz"
        )

        np.savez_compressed(
            combined_path,
            **combined
        )

        print(f"\nSaved combined data: {combined_path}")

        # Plot

        plot_model(
            model,
            all_results
        )

        print(f"Plots saved for {model}")

    del trajectory
    del velocity

# ============================================================
# COMPLETION
# ============================================================

print("\n" + "=" * 75)
print("VELOCITY AND SCORE ANALYSIS COMPLETED")
print("=" * 75)

print("Models:", MODELS)

print("Pairs per model:", N_PAIRS)

print("Expected figures:", len(MODELS))

print("Output directory:", OUTPUT_DIR)

print("=" * 75)

