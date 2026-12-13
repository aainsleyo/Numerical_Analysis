"""Generate the solver comparison and refinement figures for the mini project."""
import os
from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np
from scipy.linalg import cholesky_banded, cho_solve_banded
import Assignment2 as fd
import greenfuncsolver as gf
# Suggestion: Dense matrix-vector products usually benefit little from extra BLAS threads.
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

# Parameters
MU = 3.0
GRID_SIZES = (100, 200, 400, 800, 1600, 3200)
TIME_STEPS = (0.04, 0.02, 0.01, 0.005)
JOINT_PAIRS = ((50, 0.08), (200, 0.04), (800, 0.02), (3200, 0.01))

# Initial Profile
def initial_profile(x):
    return 0.5 * np.cos(np.pi * x / 2)

# Save figures
def save_figure(fig, folder, filename):
    fig.savefig(folder / filename, dpi=220, facecolor="white")
    plt.close(fig)

# Plotting functions
def plot_comparison(folder):
    """Run the original solver functions directly for the comparison plot."""
    n, dt, tf = 400, 0.01, 2.0
    x = np.linspace(-1, 1, n + 1)
    u0 = initial_profile(x)
    _, t_fd, max_fd, u_fd = fd.solve_pde(u0.copy(), MU, n, dt, tf)
    _, t_gf, history = gf.solve_pde(u0.copy(), MU, n, dt, tf, gf.green_func)
    max_gf = [profile.max() for profile in history]

    fig, (profile, maximum) = plt.subplots(1, 2, figsize=(10.4, 4), layout="constrained")
    profile.plot(x, u_fd, label="Finite difference")
    profile.plot(x, history[-1], "--", label="Green’s function")
    profile.set(xlabel=r"$x$", ylabel=r"$u(x,t_f)$", title="Final profiles")
    maximum.plot(t_fd, max_fd, label="Finite difference")
    maximum.plot(t_gf, max_gf, "--", label="Green’s function")
    maximum.set(xlabel=r"$t$", ylabel=r"$\max_x u(x,t)$", title="Peak over time")
    for ax in (profile, maximum):
        ax.legend()
    fig.suptitle(r"Solver comparison at $n=400$, $\Delta t=0.01$ and $t_f=2$")
    save_figure(fig, folder, "solver_comparison_rerun.png")
    print(f"Final maximum difference (t=2): {np.max(np.abs(history[-1] - u_fd)):.6e}")


def finite_difference_final(n, dt, tf):
    """Use the Assignment 2 stencil and update with a banded factorization."""
    x = np.linspace(-1, 1, n + 1)
    u = np.zeros(n + 1)
    u[1:-1] = initial_profile(x[1:-1])
    r = dt / (2 / n) ** 2
    bands = np.zeros((2, n - 1))
    bands[0, :] = 1 + 2 * r
    bands[1, :-1] = -r
    factor = cholesky_banded(bands, lower=True)

    for _ in range(round(tf / dt)):
        interior = u[1:-1]
        rhs = interior + dt * MU * np.sin(interior)
        u[1:-1] = cho_solve_banded((factor, True), rhs, check_finite=False)

    return u

# Green Matrix
def green_matrix(x, dt):
    """Build the same trapezoid-weighted matrix in blocks of rows."""
    weights = np.full(x.size, x[1] - x[0])
    weights[[0, -1]] *= 0.5
    matrix = np.empty((x.size, x.size))
    for start in range(0, x.size, 256):
        rows = slice(start, start + 256)
        matrix[rows] = gf.green_func(x[rows, None], x[None, :], d=dt) * weights
    return matrix

# Green Final
def green_final(n, dt, tf):
    x = np.linspace(-1, 1, n + 1)
    matrix = green_matrix(x, dt)
    u = initial_profile(x)
    u[[0, -1]] = 0

    for _ in range(round(tf / dt)):
        rhs = u + dt * MU * np.sin(u)
        u = matrix @ rhs
        u[[0, -1]] = 0

    return u

# Run Refinement
def run_refinement():
    tf = 10.0
    pairs = set(JOINT_PAIRS)
    pairs.update((n, dt) for n in GRID_SIZES for dt in TIME_STEPS)
    fd_reference = finite_difference_final(6400, 0.01, tf)
    differences = {}
    fd_errors = {}

    for n, dt in sorted(pairs):
        u_fd = finite_difference_final(n, dt, tf)
        u_gf = green_final(n, dt, tf)
        differences[n, dt] = np.max(np.abs(u_gf - u_fd))
        if dt == 0.01 and n in GRID_SIZES:
            fd_errors[n] = np.max(np.abs(u_fd - fd_reference[::6400 // n]))
        print(f"n={n:4d}  dt={dt:.3f}  D={differences[n, dt]:.6e}", flush=True)

    return differences, fd_errors

# Plotting functions
def plot_joint_refinement(differences, folder):
    n = np.array([n for n, _ in JOINT_PAIRS])
    dt = np.array([dt for _, dt in JOINT_PAIRS])
    h_squared = (2 / n) ** 2
    errors = [differences[pair] for pair in JOINT_PAIRS]
    fig, (vs_time, vs_space) = plt.subplots(1, 2, figsize=(10.4, 4.2), layout="constrained")
    vs_time.loglog(dt, errors, "o-", label="Solver difference")
    vs_time.loglog(dt, errors[0] * (dt / dt[0]) ** 2, ":", label=r"$\Delta t^2$ guide")
    vs_time.set_xticks(dt, [f"{value:g}\n$n={count}$" for value, count in zip(dt, n)])
    vs_time.minorticks_off()
    vs_time.set(xlabel=r"Time step $\Delta t$", ylabel=r"Final-time difference $D$")
    vs_time.legend()

    vs_space.loglog(h_squared, errors, "o-")
    vs_space.set(xlabel=r"Squared grid spacing $h^2$", ylabel=r"Final-time difference $D$")
    for ax in (vs_time, vs_space):
        ax.invert_xaxis()
    fig.suptitle(r"Joint refinement at $t_f=10$")
    save_figure(fig, folder, "joint_refinement.png")

# Plotting functions
def plot_fixed_step_refinement(differences, fd_errors, folder):
    n = np.array(GRID_SIZES)
    h_squared = (2 / n) ** 2
    dt = np.array(TIME_STEPS)
    errors = np.array([[differences[count, step] for count in n] for step in dt])

    fig, (vs_space, vs_time, scaled) = plt.subplots(1, 3, figsize=(13.2, 4.25), layout="constrained")
    for step, row in zip(dt, errors):
        label = rf"$\Delta t={step:g}$"
        vs_space.loglog(h_squared, row, "o-", markersize=4, label=label)
        scaled.semilogx(h_squared, row * step**2 / h_squared, "o-", markersize=4, label=label)
    vs_space.loglog(
        h_squared, [fd_errors[count] for count in n], "--", color="0.3",
        label="FD spatial difference",
    )
    for count, column in zip(n, errors.T):
        vs_time.loglog(dt, column, "o-", markersize=4, label=f"$n={count}$")

    vs_space.set(title="Fixed time step", xlabel=r"$h^2$", ylabel=r"Difference $D$")
    vs_time.set(title="Fixed spatial grid", xlabel=r"$\Delta t$", ylabel=r"Difference $D$")
    vs_time.set_xticks(dt, [f"{step:g}" for step in dt])
    vs_time.minorticks_off()
    scaled.set(title="Rescaled difference", xlabel=r"$h^2$", ylabel=r"$D\,\Delta t^2/h^2$")
    for ax in (vs_space, vs_time, scaled):
        ax.invert_xaxis()
        ax.legend(fontsize=8)
    fig.suptitle(r"Spatial and temporal refinement at $t_f=10$")
    save_figure(fig, folder, "fixed_step_refinement.png")

# Main function
def main():
    plt.rcParams.update({
        "axes.grid": True,
        "grid.alpha": 0.28,
        "axes.spines.top": False,
        "axes.spines.right": False,
    })
    folder = Path(__file__).resolve().parent / "mini_project_figures"
    folder.mkdir(exist_ok=True) # Create the folder if it doesn't exist
    plot_comparison(folder)
    differences, fd_errors = run_refinement()
    plot_joint_refinement(differences, folder)
    plot_fixed_step_refinement(differences, fd_errors, folder)
    print(f"Figures saved in {folder}")


if __name__ == "__main__":
    main()
