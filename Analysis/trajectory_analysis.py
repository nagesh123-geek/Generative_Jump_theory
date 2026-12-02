
import os
import gc
import csv
import numpy as np

import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt

from scipy.ndimage import gaussian_filter


# ============================================================
# 1. CONFIGURATION
# ============================================================

DPI = 600

DATA_FILE = "../ENHANCE_SAMPLING/TRPCAGE/100_DATA_TRPCAGE.npy"

TRAJECTORY_FILES = {

    "DDPM": "../ENHANCE_SAMPLING/TRPCAGE/Diffusion_trpcage/Diffusion/trajectory/diffusion_trajectory_transformer.npy",

    "RF": "../ENHANCE_SAMPLING/TRPCAGE/Flow_trpcage/trpcage_four_flow_codes/runs/linear_transformer/trajectory_250000.npy",

    "DTM": "../DTM/dtm_trajectory/samples/50000/batched/dtm_trajectory_50000.npy",

    "GM": "../generator_matching/trpcage_jump_gm/jump_trajectories.npy",
}

OUTPUT_DIR = "jump_pair_analysis"

N_PAIRS = 19

N_SAMPLES = 250000

GRID_SIZE = 128

BANDWIDTH_FACTOR = 1.0

SAVE_DENSITY_GRIDS = True

SAVE_PLOTS = True

DENSITY_EPS = 1e-12

SEED = 42

np.random.seed(SEED)

os.makedirs(OUTPUT_DIR, exist_ok=True)


# ============================================================
# 2. MODEL COLORS AND MARKERS
# ============================================================

COLORS = {"DDPM": "#0072B2","RF": "#D55E00","DTM": "#009E73","GM": "#CC79A7"}

MARKERS = {"DDPM": "o","RF": "s","DTM": "^","GM": "D"}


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

    "legend.fontsize": 10,

    "lines.linewidth": 2.2,

    "lines.markersize": 5,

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

    "grid.alpha": 0.35,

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
# 4. AXES FORMATTING
# ============================================================

def format_axes(ax):

    for spine in ax.spines.values():

        spine.set_visible(True)

        spine.set_linewidth(1.1)

        spine.set_color("black")

    ax.minorticks_on()

    ax.tick_params(
        axis="both",
        which="major",
        direction="in",
        length=5,
        width=1.0,
        top=True,
        right=True
    )

    ax.tick_params(
        axis="both",
        which="minor",
        direction="in",
        length=3,
        width=0.7,
        top=True,
        right=True
    )

    ax.set_axisbelow(True)

    ax.grid(
        True,
        which="major",
        axis="both",
        linestyle="--",
        linewidth=0.6,
        alpha=0.35
    )

    ax.grid(
        True,
        which="minor",
        axis="both",
        linestyle=":",
        linewidth=0.4,
        alpha=0.2
    )


# ============================================================
# 5. SAVE FIGURES
# ============================================================

def save_figure(fig, filename):

    base, _ = os.path.splitext(filename)

    fig.tight_layout()

    fig.savefig(
        base + ".png",
        dpi=DPI,
        bbox_inches="tight"
    )

    fig.savefig(
        base + ".pdf",
        bbox_inches="tight"
    )

    fig.savefig(
        base + ".svg",
        bbox_inches="tight"
    )

    plt.close(fig)


# ============================================================
# 6. LOAD AND STANDARDIZE TRAJECTORIES
# ============================================================

print("\nLoading real data...", flush=True)

data = np.load(DATA_FILE)[:N_SAMPLES]

assert data.ndim == 2

assert data.shape[1] == 38

print("Real data shape:", data.shape, flush=True)


trajectories = {}


for name, filename in TRAJECTORY_FILES.items():

    print(f"\nLoading {name}...", flush=True)

    trajectory = np.load(filename)[:250000]

    assert trajectory.ndim == 3

    assert trajectory.shape[-1] == 38

    print(
        "Original shape:",
        trajectory.shape,
        flush=True
    )

    # --------------------------------------------------------
    # DTM: (samples, time, dimensions)
    # Convert to (time, samples, dimensions)
    # --------------------------------------------------------

    if name == "DTM":

        trajectory = np.transpose(
            trajectory,
            (1, 0, 2)
        )

        print(
            "DTM transposed:",
            trajectory.shape,
            flush=True
        )

    # --------------------------------------------------------
    # Select common number of samples
    # --------------------------------------------------------

    n_available = trajectory.shape[1]

    if n_available < N_SAMPLES:

        raise ValueError(
            f"{name} has only {n_available} samples."
        )

    if n_available > N_SAMPLES:

        indices = np.random.choice(
            n_available,
            size=N_SAMPLES,
            replace=False
        )

        trajectory = trajectory[:, indices, :]

    # --------------------------------------------------------
    # Validate
    # --------------------------------------------------------

    assert trajectory.shape[1] == N_SAMPLES

    assert trajectory.shape[2] == 38

    trajectories[name] = trajectory

    print(
        f"{name} final shape: {trajectory.shape}",
        flush=True
    )

    del trajectory

    gc.collect()


print("\nAll trajectories loaded successfully.", flush=True)


# ============================================================
# 7. KDE BANDWIDTH ESTIMATION
# ============================================================

def estimate_bandwidth(X):

    n, d = X.shape

    std = np.std(X, axis=0)

    q25 = np.percentile(X, 25, axis=0)

    q75 = np.percentile(X, 75, axis=0)

    robust_std = (q75 - q25) / 1.349

    scale = np.minimum(std, robust_std)

    scale = np.where(
        scale > 1e-8,
        scale,
        std
    )

    scale = np.maximum(
        scale,
        1e-6
    )

    factor = n ** (-1.0 / (d + 4.0))

    bandwidth = BANDWIDTH_FACTOR * factor * scale

    return bandwidth


# ============================================================
# 8. CREATE COMMON GRID
# ============================================================

def create_grid(data_pair, trajectory_pair, bandwidth):

    pooled = np.concatenate(
        [
            data_pair,
            trajectory_pair.reshape(-1, 2)
        ],
        axis=0
    )

    minimum = pooled.min(axis=0)

    maximum = pooled.max(axis=0)

    padding = 4.0 * bandwidth

    x_min = minimum[0] - padding[0]

    x_max = maximum[0] + padding[0]

    y_min = minimum[1] - padding[1]

    y_max = maximum[1] + padding[1]

    x_axis = np.linspace(
        x_min,
        x_max,
        GRID_SIZE
    )

    y_axis = np.linspace(
        y_min,
        y_max,
        GRID_SIZE
    )

    dx = x_axis[1] - x_axis[0]

    dy = y_axis[1] - y_axis[0]

    return x_axis, y_axis, dx, dy


# ============================================================
# 9. NUMERICAL 2D GAUSSIAN KDE
# ============================================================

def numerical_kde(
    samples,
    x_axis,
    y_axis,
    bandwidth,
    dx,
    dy
):

    H, _, _ = np.histogram2d(
        samples[:, 0],
        samples[:, 1],
        bins=[
            np.append(
                x_axis - dx / 2,
                x_axis[-1] + dx / 2
            ),
            np.append(
                y_axis - dy / 2,
                y_axis[-1] + dy / 2
            )
        ]
    )

    density = H / (len(samples) * dx * dy)

    sigma_x = bandwidth[0] / dx

    sigma_y = bandwidth[1] / dy

    density = gaussian_filter(
        density,
        sigma=(sigma_x, sigma_y),
        mode="constant",
        truncate=4.0
    )

    integral = density.sum() * dx * dy

    if integral > 0:

        density /= integral

    density = np.maximum(
        density,
        DENSITY_EPS
    )

    density /= density.sum() * dx * dy

    return density


# ============================================================
# 10. KL DIVERGENCE
# ============================================================

def calculate_kl(p, pdata, dx, dy):

    log_ratio = np.log(
        np.maximum(p, DENSITY_EPS)
        /
        np.maximum(pdata, DENSITY_EPS)
    )

    kl = np.sum(
        p * log_ratio
    ) * dx * dy

    return kl, log_ratio


# ============================================================
# 11. JUMP MECHANISM AND KL FLUX
# ============================================================

def calculate_jump_flux(
    p,
    score,
    log_ratio,
    dx,
    dy
):

    positive = np.maximum(
        score,
        0.0
    )

    negative = np.maximum(
        -score,
        0.0
    )

    source_flux = negative * p

    destination_flux = positive * p

    area = dx * dy

    A_source = np.sum(source_flux) * area

    A_destination = np.sum(destination_flux) * area

    if A_source > 1e-15:

        G_source = (
            np.sum(source_flux * log_ratio)
            * area
            / A_source
        )

    else:

        G_source = 0.0

    if A_destination > 1e-15:

        G_destination = (
            np.sum(destination_flux * log_ratio)
            * area
            / A_destination
        )

    else:

        G_destination = 0.0

    activity = 0.5 * (
        A_source + A_destination
    )

    flux_derivative = (
        np.sum(score * p * log_ratio)
        * area
    )

    decomposition_derivative = (
        A_destination * G_destination
        -
        A_source * G_source
    )

    return {

        "activity_source": A_source,

        "activity_destination": A_destination,

        "activity": activity,

        "source_discrepancy": G_source,

        "destination_discrepancy": G_destination,

        "flux_derivative": flux_derivative,

        "decomposition_derivative": decomposition_derivative
    }


# ============================================================
# 12. PLOTTING FUNCTIONS
# ============================================================

def save_line_plot(
    times,
    values,
    ylabel,
    title,
    filename,
    color=None
):

    fig, ax = plt.subplots(
        figsize=(7, 5)
    )

    ax.plot(
        times,
        values,
        linewidth=2.2,
        color=color
    )

    ax.set_xlabel("Time")

    ax.set_ylabel(ylabel)

    ax.set_title(title)

    format_axes(ax)

    save_figure(fig, filename)


def save_comparison_plot(
    times,
    y1,
    y2,
    label1,
    label2,
    ylabel,
    title,
    filename,
    color1=None,
    color2=None
):

    fig, ax = plt.subplots(
        figsize=(7, 5)
    )

    ax.plot(
        times,
        y1,
        linewidth=2.2,
        color=color1,
        label=label1
    )

    ax.plot(
        times,
        y2,
        linewidth=2.2,
        linestyle="--",
        color=color2,
        label=label2
    )

    ax.set_xlabel("Time")

    ax.set_ylabel(ylabel)

    ax.set_title(title)

    ax.legend(
        loc="best",
        frameon=True,
        edgecolor="black",
        fancybox=False
    )

    format_axes(ax)

    save_figure(fig, filename)


# ============================================================
# 13. ANALYZE ONE PSI-PHI PAIR
# ============================================================

def analyze_pair(
    path_name,
    trajectory,
    real_data,
    pair_index
):

    print(
        f"\n{path_name} | Pair {pair_index + 1}",
        flush=True
    )

    dims = [
        2 * pair_index,
        2 * pair_index + 1
    ]

    # --------------------------------------------------------
    # Extract dimensions
    # --------------------------------------------------------

    Xdata = real_data[:, dims].astype(
        np.float64
    )

    Xt_all = trajectory[:, :, dims].astype(
        np.float64
    )

    n_times = Xt_all.shape[0]

    times = np.linspace(
        0.0,
        1.0,
        n_times
    )

    # --------------------------------------------------------
    # Standardize using real data
    # --------------------------------------------------------

    mean = Xdata.mean(axis=0)

    std = Xdata.std(axis=0)

    std = np.maximum(
        std,
        1e-8
    )

    Xdata = (
        Xdata - mean
    ) / std

    Xt_all = (
        Xt_all - mean[None, None, :]
    ) / std[None, None, :]

    # --------------------------------------------------------
    # Bandwidth
    # --------------------------------------------------------

    bandwidth = estimate_bandwidth(Xdata)

    print(
        "Bandwidth:",
        bandwidth,
        flush=True
    )

    # --------------------------------------------------------
    # Common grid
    # --------------------------------------------------------

    x_axis, y_axis, dx, dy = create_grid(
        Xdata,
        Xt_all,
        bandwidth
    )

    # --------------------------------------------------------
    # Real-data density
    # --------------------------------------------------------

    pdata = numerical_kde(
        Xdata,
        x_axis,
        y_axis,
        bandwidth,
        dx,
        dy
    )

    # --------------------------------------------------------
    # Estimate p_t
    # --------------------------------------------------------

    density_grids = np.zeros(
        (
            n_times,
            GRID_SIZE,
            GRID_SIZE
        ),
        dtype=np.float32
    )

    for k in range(n_times):

        density_grids[k] = numerical_kde(
            Xt_all[k],
            x_axis,
            y_axis,
            bandwidth,
            dx,
            dy
        )

        if k % 50 == 0:

            print(
                f"{path_name} Pair {pair_index + 1}: "
                f"KDE {k}/{n_times}",
                flush=True
            )

    # --------------------------------------------------------
    # Temporal score
    # --------------------------------------------------------

    log_density_grids = np.log(
        np.maximum(
            density_grids,
            DENSITY_EPS
        )
    )

    score_grids = np.gradient(
        log_density_grids,
        times,
        axis=0,
        edge_order=2 if n_times >= 3 else 1
    )

    # --------------------------------------------------------
    # Allocate arrays
    # --------------------------------------------------------

    kl = np.zeros(n_times)

    activity = np.zeros(n_times)

    activity_source = np.zeros(n_times)

    activity_destination = np.zeros(n_times)

    source_discrepancy = np.zeros(n_times)

    destination_discrepancy = np.zeros(n_times)

    flux_derivative = np.zeros(n_times)

    decomposition_derivative = np.zeros(n_times)

    positive_rate_mean = np.zeros(n_times)

    negative_rate_mean = np.zeros(n_times)

    balance_error = np.zeros(n_times)

    # --------------------------------------------------------
    # Calculate quantities
    # --------------------------------------------------------

    for k in range(n_times):

        p = density_grids[k]

        score = score_grids[k]

        kl[k], log_ratio = calculate_kl(
            p,
            pdata,
            dx,
            dy
        )

        q = calculate_jump_flux(
            p,
            score,
            log_ratio,
            dx,
            dy
        )

        activity[k] = q["activity"]

        activity_source[k] = q["activity_source"]

        activity_destination[k] = q["activity_destination"]

        source_discrepancy[k] = q["source_discrepancy"]

        destination_discrepancy[k] = q["destination_discrepancy"]

        flux_derivative[k] = q["flux_derivative"]

        decomposition_derivative[k] = q[
            "decomposition_derivative"
        ]

        positive_rate_mean[k] = np.mean(
            np.maximum(score, 0.0)
        )

        negative_rate_mean[k] = np.mean(
            np.maximum(-score, 0.0)
        )

        balance_error[k] = (
            activity_destination[k]
            -
            activity_source[k]
        )

    # --------------------------------------------------------
    # Finite-difference KL derivative
    # --------------------------------------------------------

    finite_difference_kl = np.gradient(
        kl,
        times
    )

    # --------------------------------------------------------
    # Output directory
    # --------------------------------------------------------

    pair_dir = os.path.join(
        OUTPUT_DIR,
        path_name,
        f"pair_{pair_index + 1:02d}"
    )

    os.makedirs(
        pair_dir,
        exist_ok=True
    )

    # --------------------------------------------------------
    # Save results
    # --------------------------------------------------------

    save_dictionary = {

        "time": times,

        "kl": kl,

        "finite_difference_kl": finite_difference_kl,

        "flux_derivative": flux_derivative,

        "decomposition_derivative": decomposition_derivative,

        "activity": activity,

        "activity_source": activity_source,

        "activity_destination": activity_destination,

        "source_discrepancy": source_discrepancy,

        "destination_discrepancy": destination_discrepancy,

        "positive_rate_mean": positive_rate_mean,

        "negative_rate_mean": negative_rate_mean,

        "balance_error": balance_error,

        "bandwidth": bandwidth,

        "x_axis": x_axis,

        "y_axis": y_axis,

        "psi_phi_dimensions": np.array(dims),

        "real_data_mean": mean,

        "real_data_std": std
    }

    if SAVE_DENSITY_GRIDS:

        save_dictionary["p_data"] = pdata.astype(
            np.float32
        )

        save_dictionary["p_t"] = density_grids

        save_dictionary["temporal_score_grid"] = score_grids.astype(
            np.float32
        )

    np.savez_compressed(
        os.path.join(
            pair_dir,
            "jump_kl_analysis.npz"
        ),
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
            "KL divergence",
            f"{path_name} | Pair {pair_index + 1}",
            os.path.join(pair_dir, "kl.png"),
            color=color
        )

        save_comparison_plot(
            times,
            activity_source,
            activity_destination,
            "Source activity",
            "Destination activity",
            "Jump activity",
            "Jump activity",
            os.path.join(pair_dir, "activity.png"),
            color1=color,
            color2="black"
        )

        save_line_plot(
            times,
            flux_derivative,
            r"$dD_{\mathrm{KL}}/dt$",
            "Jump-flux KL derivative",
            os.path.join(pair_dir, "flux_derivative.png"),
            color=color
        )

        save_line_plot(
            times,
            finite_difference_kl,
            r"$dD_{\mathrm{KL}}/dt$",
            "Finite-difference KL derivative",
            os.path.join(pair_dir, "finite_difference_kl.png"),
            color=color
        )

        save_comparison_plot(
            times,
            flux_derivative,
            finite_difference_kl,
            "Jump flux",
            "Finite difference",
            r"$dD_{\mathrm{KL}}/dt$",
            "KL derivative comparison",
            os.path.join(pair_dir, "kl_derivative_comparison.png"),
            color1=color,
            color2="black"
        )

        save_comparison_plot(
            times,
            source_discrepancy,
            destination_discrepancy,
            "Source",
            "Destination",
            "Mean log-density ratio",
            "Source and destination discrepancy",
            os.path.join(pair_dir, "source_destination_discrepancy.png"),
            color1=color,
            color2="black"
        )

        save_line_plot(
            times,
            balance_error,
            "Destination activity - source activity",
            "Probability flux balance error",
            os.path.join(pair_dir, "flux_balance.png"),
            color=color
        )

    # --------------------------------------------------------
    # Diagnostics
    # --------------------------------------------------------

    print("Initial KL:", kl[0], flush=True)

    print("Final KL:", kl[-1], flush=True)

    print("Initial activity:", activity[0], flush=True)

    print("Final activity:", activity[-1], flush=True)

    print(
        "Mean absolute flux balance error:",
        np.mean(np.abs(balance_error)),
        flush=True
    )

    print(
        "Mean absolute KL derivative difference:",
        np.mean(
            np.abs(
                flux_derivative -
                finite_difference_kl
            )
        ),
        flush=True
    )

    result = {

        "pair": pair_index + 1,

        "initial_kl": kl[0],

        "final_kl": kl[-1],

        "initial_activity": activity[0],

        "final_activity": activity[-1]
    }

    del density_grids

    del score_grids

    del log_density_grids

    del Xt_all

    del pdata

    gc.collect()

    return result


# ============================================================
# 14. MAIN LOOP
# ============================================================

summary = []

for path_name, trajectory in trajectories.items():

    print("\n")

    print("=" * 70)

    print("ANALYZING MODEL:", path_name)

    print("=" * 70)

    for pair_index in range(N_PAIRS):

        result = analyze_pair(
            path_name,
            trajectory,
            data,
            pair_index
        )

        result["path"] = path_name

        summary.append(result)

    print(
        f"\nCompleted {path_name}",
        flush=True
    )


# ============================================================
# 15. SAVE SUMMARY
# ============================================================

summary_file = os.path.join(
    OUTPUT_DIR,
    "summary.csv"
)

fieldnames = [

    "path",

    "pair",

    "initial_kl",

    "final_kl",

    "initial_activity",

    "final_activity"
]

with open(
    summary_file,
    "w",
    newline=""
) as f:

    writer = csv.DictWriter(
        f,
        fieldnames=fieldnames
    )

    writer.writeheader()

    writer.writerows(summary)


# ============================================================
# 16. FINISHED
# ============================================================

print("\n")

print("=" * 70)

print("ALL ANALYSIS COMPLETED")

print("Output directory:", OUTPUT_DIR)

print("=" * 70)

