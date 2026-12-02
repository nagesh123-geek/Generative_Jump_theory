import os
import gc
import csv
import numpy as np
import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
from scipy.ndimage import gaussian_filter
from scipy.interpolate import RegularGridInterpolator


# ============================================================
# 1. CONFIGURATION
# ============================================================

DPI = 600

DATA_FILE = "../ENHANCE_SAMPLING/TRPCAGE/100_DATA_TRPCAGE.npy"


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
OUTPUT_DIR = "velocity_score_kl_analysis"

N_PAIRS = 19
GRID_SIZE = 128

BANDWIDTH_FACTOR = 1.0
DENSITY_EPS = 1e-12

SAVE_DENSITY_GRIDS = True
SAVE_PLOTS = True

SEED = 42
np.random.seed(SEED)

os.makedirs(OUTPUT_DIR, exist_ok=True)


# ============================================================
# 2. COLORS
# ============================================================

COLORS = {
    "DDPM": "#0072B2",
    "RF": "#D55E00",
    "DTM": "#009E73",
    "GM": "#CC79A7",
}


# ============================================================
# 3. MATPLOTLIB CONFIGURATION
# ============================================================

plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["Times New Roman", "DejaVu Serif"],
    "mathtext.fontset": "stix",
    "font.size": 11,
    "axes.labelsize": 13,
    "axes.titlesize": 13,
    "xtick.labelsize": 11,
    "ytick.labelsize": 11,
    "legend.fontsize": 9,
    "lines.linewidth": 2.0,
    "axes.linewidth": 1.1,
    "axes.edgecolor": "black",
    "axes.labelcolor": "black",
    "xtick.color": "black",
    "ytick.color": "black",
    "xtick.direction": "in",
    "ytick.direction": "in",
    "xtick.major.size": 5,
    "ytick.major.size": 5,
    "xtick.minor.size": 3,
    "ytick.minor.size": 3,
    "xtick.major.width": 1.0,
    "ytick.major.width": 1.0,
    "xtick.minor.width": 0.7,
    "ytick.minor.width": 0.7,
    "xtick.minor.visible": True,
    "ytick.minor.visible": True,
    "axes.grid": True,
    "axes.grid.axis": "both",
    "axes.grid.which": "major",
    "grid.linestyle": "--",
    "grid.linewidth": 0.6,
    "grid.alpha": 0.30,
    "legend.frameon": True,
    "legend.edgecolor": "black",
    "legend.fancybox": False,
    "figure.dpi": 150,
    "savefig.dpi": DPI,
    "savefig.bbox": "tight",
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "axes.spines.top": True,
    "axes.spines.right": True,
})


# ============================================================
# 4. PLOTTING UTILITIES
# ============================================================

def format_axes(ax):
    for spine in ax.spines.values():
        spine.set_visible(True)
        spine.set_linewidth(1.1)
        spine.set_color("black")

    ax.minorticks_on()
    ax.tick_params(
        axis="both", which="major", direction="in",
        length=5, width=1.0, top=True, right=True
    )
    ax.tick_params(
        axis="both", which="minor", direction="in",
        length=3, width=0.7, top=True, right=True
    )
    ax.set_axisbelow(True)
    ax.grid(
        True, which="major", axis="both",
        linestyle="--", linewidth=0.6, alpha=0.30
    )
    ax.grid(
        True, which="minor", axis="both",
        linestyle=":", linewidth=0.4, alpha=0.15
    )


def save_figure(fig, filename):
    base, _ = os.path.splitext(filename)
    fig.tight_layout()
    fig.savefig(base + ".png", dpi=DPI, bbox_inches="tight")
    fig.savefig(base + ".pdf", bbox_inches="tight")
    fig.savefig(base + ".svg", bbox_inches="tight")
    plt.close(fig)


def save_line_plot(times, values, ylabel, title, filename, color="black"):
    fig, ax = plt.subplots(figsize=(7, 5))
    ax.plot(times, values, color=color, linewidth=2.2)
    ax.axhline(0.0, color="gray", linewidth=0.8, linestyle=":")
    ax.set_xlabel("Time")
    ax.set_ylabel(ylabel)
    ax.set_title(title)
    format_axes(ax)
    save_figure(fig, filename)


def save_comparison_plot(
    times, y1, y2, label1, label2, ylabel, title,
    filename, color1="black", color2="red"
):
    fig, ax = plt.subplots(figsize=(7, 5))
    ax.plot(times, y1, color=color1, label=label1, linewidth=2.2)
    ax.plot(
        times, y2, color=color2, label=label2,
        linewidth=2.0, linestyle="--"
    )
    ax.axhline(0.0, color="gray", linewidth=0.8, linestyle=":")
    ax.set_xlabel("Time")
    ax.set_ylabel(ylabel)
    ax.set_title(title)
    ax.legend(loc="best")
    format_axes(ax)
    save_figure(fig, filename)


# ============================================================
# 5. KDE BANDWIDTH
# ============================================================

def estimate_bandwidth(X):
    n, d = X.shape

    std = np.std(X, axis=0)
    q25 = np.percentile(X, 25, axis=0)
    q75 = np.percentile(X, 75, axis=0)

    robust_std = (q75 - q25) / 1.349
    scale = np.minimum(std, robust_std)

    scale = np.where(scale > 1e-8, scale, std)
    scale = np.maximum(scale, 1e-6)

    factor = n ** (-1.0 / (d + 4.0))
    return BANDWIDTH_FACTOR * factor * scale


# ============================================================
# 6. COMMON GRID
# ============================================================

def create_grid(data_pair, trajectory_pair, bandwidth):
    pooled = np.concatenate(
        [data_pair, trajectory_pair.reshape(-1, 2)],
        axis=0
    )

    minimum = pooled.min(axis=0)
    maximum = pooled.max(axis=0)

    padding = 4.0 * bandwidth

    x_axis = np.linspace(
        minimum[0] - padding[0],
        maximum[0] + padding[0],
        GRID_SIZE
    )
    y_axis = np.linspace(
        minimum[1] - padding[1],
        maximum[1] + padding[1],
        GRID_SIZE
    )

    dx = x_axis[1] - x_axis[0]
    dy = y_axis[1] - y_axis[0]

    return x_axis, y_axis, dx, dy


# ============================================================
# 7. NUMERICAL 2D GAUSSIAN KDE
# ============================================================

def numerical_kde(samples, x_axis, y_axis, bandwidth, dx, dy):
    bins_x = np.append(x_axis - dx / 2.0, x_axis[-1] + dx / 2.0)
    bins_y = np.append(y_axis - dy / 2.0, y_axis[-1] + dy / 2.0)

    H, _, _ = np.histogram2d(
        samples[:, 0],
        samples[:, 1],
        bins=[bins_x, bins_y]
    )

    density = H / (len(samples) * dx * dy)

    sigma_x = max(bandwidth[0] / dx, 0.01)
    sigma_y = max(bandwidth[1] / dy, 0.01)

    density = gaussian_filter(
        density,
        sigma=(sigma_x, sigma_y),
        mode="constant",
        truncate=4.0
    )

    integral = density.sum() * dx * dy
    if integral > 0:
        density /= integral

    density = np.maximum(density, DENSITY_EPS)
    density /= density.sum() * dx * dy

    return density


# ============================================================
# 8. KL DIVERGENCE
# ============================================================

def calculate_kl(p, pref, dx, dy):
    log_ratio = (
        np.log(np.maximum(p, DENSITY_EPS))
        - np.log(np.maximum(pref, DENSITY_EPS))
    )

    kl = np.sum(p * log_ratio) * dx * dy
    return kl, log_ratio


# ============================================================
# 9. VELOCITY FROM SAVED TRAJECTORIES
# ============================================================

def trajectory_velocity(trajectory, k, times):
    """
    trajectory shape: (n_times, n_samples, 2)

    The sample index is assumed to track the same particle/ODE
    trajectory across time.
    """
    n_times = trajectory.shape[0]

    if n_times < 2:
        raise ValueError("At least two trajectory snapshots are required.")

    if k == 0:
        return (
            trajectory[1] - trajectory[0]
        ) / (times[1] - times[0])

    if k == n_times - 1:
        return (
            trajectory[-1] - trajectory[-2]
        ) / (times[-1] - times[-2])

    return (
        trajectory[k + 1] - trajectory[k - 1]
    ) / (times[k + 1] - times[k - 1])


# ============================================================
# 10. SPATIAL SCORE AND VELOCITY-SCORE EXPECTATION
# ============================================================

def calculate_velocity_score_derivative(
    p,
    pref,
    points,
    velocity,
    x_axis,
    y_axis,
    dx,
    dy
):
    """
    Computes:
        E_{x~p_t}[v(x,t) dot (grad log p_t - grad log p_ref)]

    Scores are estimated on the common 2D KDE grid and
    interpolated at the trajectory sample locations.
    """

    log_pt = np.log(np.maximum(p, DENSITY_EPS))
    log_pref = np.log(np.maximum(pref, DENSITY_EPS))

    # np.gradient axis 0 corresponds to x; axis 1 to y.
    grad_pt_x, grad_pt_y = np.gradient(
        log_pt, dx, dy, edge_order=2
    )

    grad_ref_x, grad_ref_y = np.gradient(
        log_pref, dx, dy, edge_order=2
    )

    delta_score_x = grad_pt_x - grad_ref_x
    delta_score_y = grad_pt_y - grad_ref_y

    interp_x = RegularGridInterpolator(
        (x_axis, y_axis),
        delta_score_x,
        method="linear",
        bounds_error=False,
        fill_value=0.0
    )

    interp_y = RegularGridInterpolator(
        (x_axis, y_axis),
        delta_score_y,
        method="linear",
        bounds_error=False,
        fill_value=0.0
    )

    score_difference_x = interp_x(points)
    score_difference_y = interp_y(points)

    integrand_x = velocity[:, 0] * score_difference_x
    integrand_y = velocity[:, 1] * score_difference_y
    integrand = integrand_x + integrand_y

    result = np.mean(integrand)

    diagnostics = {
        "mean_x_contribution": np.mean(integrand_x),
        "mean_y_contribution": np.mean(integrand_y),
        "mean_absolute_integrand": np.mean(np.abs(integrand)),
        "std_integrand": np.std(integrand),
    }

    return result, diagnostics


# ============================================================
# 11. EXISTING TEMPORAL-FLUX DERIVATIVE
# ============================================================

def calculate_temporal_flux_derivative(p, temporal_score, log_ratio, dx, dy):
    """
    Since temporal_score = d(log p_t)/dt, this evaluates
        integral p_t * d(log p_t)/dt * log(p_t/p_ref) dx

    It is a density-based estimate of d KL / dt, subject to
    numerical normalization and temporal differentiation errors.
    """
    return np.sum(p * temporal_score * log_ratio) * dx * dy


# ============================================================
# 12. ANALYZE ONE PSI-PHI PAIR
# ============================================================

def analyze_pair(path_name, trajectory, real_data, pair_index):

    print(f"\n{path_name} | Pair {pair_index + 1}")

    dims = [2 * pair_index, 2 * pair_index + 1]

    Xdata = real_data[:, dims].astype(np.float64)
    Xt_all = trajectory[:, :, dims].astype(np.float64)

    n_times = Xt_all.shape[0]
    if n_times < 3:
        raise ValueError(
            f"{path_name}, pair {pair_index + 1}: "
            "at least 3 time snapshots are recommended."
        )

    times = np.linspace(0.0, 1.0, n_times)

    # --------------------------------------------------------
    # Standardize using reference data
    # --------------------------------------------------------

    mean = Xdata.mean(axis=0)
    std = np.maximum(Xdata.std(axis=0), 1e-8)

    Xdata = (Xdata - mean) / std
    Xt_all = (Xt_all - mean[None, None, :]) / std[None, None, :]

    # --------------------------------------------------------
    # KDE bandwidth and common grid
    # --------------------------------------------------------

    bandwidth = estimate_bandwidth(Xdata)

    x_axis, y_axis, dx, dy = create_grid(
        Xdata, Xt_all, bandwidth
    )

    print("Bandwidth:", bandwidth)
    print("Trajectory shape for pair:", Xt_all.shape)

    # --------------------------------------------------------
    # Reference density
    # --------------------------------------------------------

    pref = numerical_kde(
        Xdata, x_axis, y_axis, bandwidth, dx, dy
    )

    # --------------------------------------------------------
    # Estimate p_t at every saved time
    # --------------------------------------------------------

    density_grids = np.zeros(
        (n_times, GRID_SIZE, GRID_SIZE),
        dtype=np.float32
    )

    for k in range(n_times):
        density_grids[k] = numerical_kde(
            Xt_all[k], x_axis, y_axis, bandwidth, dx, dy
        )

        if (k + 1) % 25 == 0 or k == n_times - 1:
            print(
                f"  KDE snapshot {k + 1}/{n_times}",
                flush=True
            )

    # --------------------------------------------------------
    # Temporal score: d log(p_t) / dt
    # --------------------------------------------------------

    log_density_grids = np.log(
        np.maximum(density_grids, DENSITY_EPS)
    )

    temporal_score_grids = np.gradient(
        log_density_grids,
        times,
        axis=0,
        edge_order=2
    )

    # --------------------------------------------------------
    # Allocate results
    # --------------------------------------------------------

    kl = np.zeros(n_times)
    finite_difference_kl = np.zeros(n_times)

    theoretical_derivative = np.zeros(n_times)
    temporal_flux_derivative = np.zeros(n_times)

    mean_x_contribution = np.zeros(n_times)
    mean_y_contribution = np.zeros(n_times)
    mean_absolute_integrand = np.zeros(n_times)
    std_integrand = np.zeros(n_times)

    # --------------------------------------------------------
    # Evaluate all quantities at each time
    # --------------------------------------------------------

    for k in range(n_times):

        p = density_grids[k].astype(np.float64)
        temporal_score = temporal_score_grids[k].astype(np.float64)

        kl[k], log_ratio = calculate_kl(p, pref, dx, dy)

        # Density-based temporal derivative
        temporal_flux_derivative[k] = (
            calculate_temporal_flux_derivative(
                p, temporal_score, log_ratio, dx, dy
            )
        )

        # Velocity evaluated along the paired trajectories
        velocity = trajectory_velocity(Xt_all, k, times)

        # Spatial score difference and expectation
        value, diagnostics = calculate_velocity_score_derivative(
            p=p,
            pref=pref,
            points=Xt_all[k],
            velocity=velocity,
            x_axis=x_axis,
            y_axis=y_axis,
            dx=dx,
            dy=dy
        )

        theoretical_derivative[k] = value

        mean_x_contribution[k] = diagnostics["mean_x_contribution"]
        mean_y_contribution[k] = diagnostics["mean_y_contribution"]
        mean_absolute_integrand[k] = diagnostics["mean_absolute_integrand"]
        std_integrand[k] = diagnostics["std_integrand"]

        if (k + 1) % 25 == 0 or k == n_times - 1:
            print(
                f"  Derivative snapshot {k + 1}/{n_times}",
                flush=True
            )

    # --------------------------------------------------------
    # Finite-difference derivative of KL
    # --------------------------------------------------------

    finite_difference_kl = np.gradient(
        kl, times, edge_order=2
    )

    # --------------------------------------------------------
    # Output directory
    # --------------------------------------------------------

    pair_dir = os.path.join(
        OUTPUT_DIR,
        path_name,
        f"pair_{pair_index + 1:02d}"
    )
    os.makedirs(pair_dir, exist_ok=True)

    # --------------------------------------------------------
    # Save NPZ
    # --------------------------------------------------------

    save_dictionary = {
        "time": times,
        "kl": kl,

        "theoretical_derivative": theoretical_derivative,
        "finite_difference_kl": finite_difference_kl,
        "temporal_flux_derivative": temporal_flux_derivative,

        "mean_x_contribution": mean_x_contribution,
        "mean_y_contribution": mean_y_contribution,
        "mean_absolute_integrand": mean_absolute_integrand,
        "std_integrand": std_integrand,

        "bandwidth": bandwidth,
        "x_axis": x_axis,
        "y_axis": y_axis,
        "psi_phi_dimensions": np.array(dims),
        "real_data_mean": mean,
        "real_data_std": std,
    }

    if SAVE_DENSITY_GRIDS:
        save_dictionary["p_ref"] = pref.astype(np.float32)
        save_dictionary["p_t"] = density_grids
        save_dictionary["temporal_score_grid"] = (
            temporal_score_grids.astype(np.float32)
        )

    np.savez_compressed(
        os.path.join(pair_dir, "velocity_score_kl_analysis.npz"),
        **save_dictionary
    )

    # --------------------------------------------------------
    # Plots
    # --------------------------------------------------------

    if SAVE_PLOTS:
        color = COLORS[path_name]

        save_line_plot(
            times,
            kl,
            r"$D_{\mathrm{KL}}(p_t\|p_{\mathrm{ref}})$",
            f"{path_name} | Pair {pair_index + 1} | KL",
            os.path.join(pair_dir, "kl.png"),
            color=color
        )

        save_line_plot(
            times,
            theoretical_derivative,
            r"$\mathbb{E}_{p_t}[v_\theta\cdot\Delta s_t]$",
            "Velocity-score KL derivative",
            os.path.join(pair_dir, "theoretical_derivative.png"),
            color="black"
        )

        save_comparison_plot(
            times,
            theoretical_derivative,
            finite_difference_kl,
            "Velocity-score expectation",
            "Finite difference of KL",
            r"$dD_{\mathrm{KL}}/dt$",
            "Theoretical vs finite-difference derivative",
            os.path.join(pair_dir, "theoretical_vs_finite_difference.png"),
            color1="black",
            color2="#D55E00"
        )

        save_comparison_plot(
            times,
            theoretical_derivative,
            temporal_flux_derivative,
            "Velocity-score expectation",
            "Temporal density derivative",
            r"$dD_{\mathrm{KL}}/dt$",
            "Velocity-score vs temporal-density derivative",
            os.path.join(pair_dir, "theoretical_vs_temporal_flux.png"),
            color1="black",
            color2="#0072B2"
        )

        save_line_plot(
            times,
            mean_x_contribution,
            r"$\mathbb{E}[v_x\Delta s_x]$",
            "X-coordinate contribution",
            os.path.join(pair_dir, "x_contribution.png"),
            color="#0072B2"
        )

        save_line_plot(
            times,
            mean_y_contribution,
            r"$\mathbb{E}[v_y\Delta s_y]$",
            "Y-coordinate contribution",
            os.path.join(pair_dir, "y_contribution.png"),
            color="#D55E00"
        )

        save_line_plot(
            times,
            mean_absolute_integrand,
            r"$\mathbb{E}[|v\cdot\Delta s|]$",
            "Mean absolute velocity-score integrand",
            os.path.join(pair_dir, "mean_absolute_integrand.png"),
            color=color
        )

    # --------------------------------------------------------
    # Diagnostics
    # --------------------------------------------------------

    print("Initial KL:", kl[0])
    print("Final KL:", kl[-1])

    print(
        "Mean abs difference: theoretical vs FD:",
        np.mean(np.abs(theoretical_derivative - finite_difference_kl))
    )

    print(
        "Mean abs difference: theoretical vs temporal density:",
        np.mean(np.abs(theoretical_derivative - temporal_flux_derivative))
    )

    result = {
        "path": path_name,
        "pair": pair_index + 1,
        "initial_kl": kl[0],
        "final_kl": kl[-1],
        "mean_theoretical_derivative": np.mean(theoretical_derivative),
        "mean_fd_derivative": np.mean(finite_difference_kl),
        "mean_temporal_flux_derivative": np.mean(temporal_flux_derivative),
        "mae_theoretical_vs_fd": np.mean(
            np.abs(theoretical_derivative - finite_difference_kl)
        ),
        "mae_theoretical_vs_temporal": np.mean(
            np.abs(theoretical_derivative - temporal_flux_derivative)
        ),
    }

    del density_grids
    del log_density_grids
    del temporal_score_grids
    gc.collect()

    return result


# ============================================================
# 13. LOAD DATA
# ============================================================

print("Loading reference data:", DATA_FILE)
data = np.load(DATA_FILE)

if data.ndim != 2 or data.shape[1] != 38:
    raise ValueError(
        f"Expected reference data with shape (N, 38), got {data.shape}"
    )

data = data[:250000].astype(np.float64)
print("Reference data shape:", data.shape)

trajectories = {}

for name, filename in TRAJECTORY_FILES.items():

    print("Loading trajectory:", name, filename)

    trajectory = np.load(
        filename,
        mmap_mode="r"
    )

    if trajectory.ndim != 3 or trajectory.shape[-1] != 38:
        raise ValueError(
            f"{name}: expected 3D trajectory with 38 dimensions, "
            f"got {trajectory.shape}"
        )

    # --------------------------------------------------------
    # DTM: (N, T, D) -> (T, N, D)
    # --------------------------------------------------------

    if name == "DTM":

        print("Transposing DTM trajectory...")

        trajectory = trajectory.transpose(1, 0, 2)

    # --------------------------------------------------------
    # VALIDATE SAMPLE DIMENSION
    # --------------------------------------------------------

    if trajectory.shape[1] != data.shape[0]:

        print(
            f"WARNING: {name} has {trajectory.shape[1]} samples, "
            f"reference has {data.shape[0]} samples."
        )
    trajectory = trajectory[:, :250000, :]

    trajectories[name] = trajectory

    print(f"{name}: {trajectory.shape}")

# ============================================================
# 14. MAIN ANALYSIS
# ============================================================

summary = []

for path_name, trajectory in trajectories.items():

    print("\n")
    print("=" * 75)
    print("ANALYZING PATH:", path_name)
    print("=" * 75)

    # Ensure the sample count is consistent with reference data.
    n_samples = min(trajectory.shape[1], data.shape[0])

    for pair_index in range(N_PAIRS):

        result = analyze_pair(
            path_name=path_name,
            trajectory=trajectory[:, :n_samples, :],
            real_data=data[:n_samples],
            pair_index=pair_index
        )

        summary.append(result)

        # Save incrementally, so partial results survive interruptions.
        summary_file = os.path.join(OUTPUT_DIR, "summary.csv")
        fieldnames = list(summary[0].keys())

        with open(summary_file, "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(summary)

        print(
            f"Completed {path_name}, pair {pair_index + 1}/{N_PAIRS}",
            flush=True
        )


# ============================================================
# 15. FINAL SUMMARY
# ============================================================

summary_file = os.path.join(OUTPUT_DIR, "summary.csv")

if summary:
    fieldnames = list(summary[0].keys())

    with open(summary_file, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(summary)

print("\n")
print("=" * 75)
print("ALL ANALYSES COMPLETED")
print("Output directory:", OUTPUT_DIR)
print("Summary:", summary_file)
print("=" * 75)

