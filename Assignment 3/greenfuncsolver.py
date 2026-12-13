# Green's Function Solver
#from green_func import green_func

# Import Libraries
import numpy as np


# Replace this placeholder the func
def green_func(x, y, d=1.0, a=-1.0, b=1.0):
    """
    Piecewise Green's function on the interval [a,b].
    """

    if d <= 0:
        raise ValueError("d must be positive.")

    k = 1 / np.sqrt(d)

    den = np.sqrt(d) * np.sinh(k * (b - a))

    left = (
        np.sinh(k * (x - a)) *
        np.sinh(k * (b - y)) / den
    )

    right = (
        np.sinh(k * (y - a)) *
        np.sinh(k * (b - x)) / den
    )

    return np.where(x < y, left, right)


def build_matrix(x, dt, green_func):
    """Build A = GW from Equation 5."""

    # x is the grid used for both observation points and source points.
    h = x[1] - x[0]

    weights = np.full(len(x), h)
    weights[0] = weights[-1] = h / 2  # Half weights at the endpoints.

    G = np.zeros((len(x), len(x)))

    for i, x_i in enumerate(x):
        for j, y_j in enumerate(x):
            G[i, j] = green_func(x_i, y_j, d=dt)

    # G @ W scales each column of G by its source point's weight.
    A = G * weights[np.newaxis, :]

    # Optional eigenvalue diagnostic.
    # Uncomment these lines if you want to check the spectral radius.
    # eigenvalues = np.linalg.eigvals(A)
    # print("Maximum eigenvalue magnitude:", np.max(np.abs(eigenvalues)))

    return A  # Return the matrix A = GW


# COPIED AND PASTED FROM CODE FOR ASSIGNMENT 2
# Edited to fit this code^
# Solve the PDE using an implicit-explicit finite difference method.
def solve_pde(u_init, mu, n, dt, tf, green_func):

    x = np.linspace(-1, 1, n + 1)

    if dt <= 0:
        raise ValueError("dt must be positive.")

    steps = int(round(tf / dt))

    if not np.isclose(steps * dt, tf, rtol=1e-12, atol=1e-14):
        raise ValueError("Choose dt so that tf / dt is an integer.")

    # Build the update matrix once, before the time loop.
    A = build_matrix(x, dt, green_func)

    u = np.array(u_init, dtype=float, copy=True)  # Include both endpoints.
    u[0] = u[-1] = 0.0

    save_interval = max(1, steps // 100)
    times = [0.0]
    solutions = [u.copy()]

    for step in range(1, steps + 1):

        # Explicit treatment of the reaction term.
        p = u + dt * mu * np.sin(u)

        # Implicit treatment of the diffusion term using the Green's function.
        u = A @ p

        # Apply boundary conditions.
        u[0] = u[-1] = 0.0

        if step % save_interval == 0 or step == steps:
            times.append(step * dt)
            solutions.append(u.copy())

    return x, times, solutions


def print_orders(label, step_sizes, differences):
    """Print solution differences and observed convergence orders."""

    print(f"{label:>10} {'Difference':>15} {'Order':>8}")

    for k, difference in enumerate(differences):

        order = "-"

        if k > 0 and difference > 0 and differences[k - 1] > 0:
            order = f"{np.log2(differences[k - 1] / difference):.3f}"

        print(f"{step_sizes[k]:10.6f} {difference:15.6e} {order:>8}")


# COPIED FROM CODE FOR ASSIGNMENT 2
# edited to work for green's function solver
def space_convergence(green_func):
    """Halve h at fixed dt and check for second-order convergence."""

    dt = 0.05
    mu = 1.0
    tf = 0.5
    n_values = [10, 20, 40, 80, 160, 320]

    final_solutions = []

    for n in n_values:
        x = np.linspace(-1, 1, n + 1)
        u_init = np.cos((np.pi / 2) * x)

        _, _, history = solve_pde(
            u_init, mu, n, dt, tf, green_func
        )

        final_solutions.append(history[-1])

    differences = []

    for k in range(len(n_values) - 1):
        coarse = final_solutions[k]

        # Every second fine-grid point matches a coarse-grid point.
        fine = final_solutions[k + 1][::2]

        difference = np.max(np.abs(coarse - fine))
        differences.append(difference)

    h_values = 2.0 / np.array(n_values[:-1])

    print_orders("h", h_values, differences)

    return h_values, np.array(differences)


# COPIED FROM CODE FOR ASSIGNMENT 2
# edited to fit this function
def time_convergence(
    green_function,
    n=800,
    dt_values=(0.1, 0.05, 0.025, 0.0125),
    tf=0.5,
    mu=1.0
):
    """Halve dt on a fine grid and compare solutions at the same final time."""

    x = np.linspace(-1.0, 1.0, n + 1)
    u_init = np.cos(np.pi * x / 2)

    final_solutions = []

    for dt in dt_values:
        _, _, history = solve_pde(
            u_init, mu, n, dt, tf, green_function
        )

        final_solutions.append(history[-1])

    differences = []

    for larger_step, smaller_step in zip(
        final_solutions, final_solutions[1:]
    ):
        differences.append(
            np.max(np.abs(larger_step - smaller_step))
        )

    # Print raw temporal differences.
    print("\nRaw temporal differences:")

    for dt, difference in zip(dt_values[:-1], differences):
        print(
            f"dt = {dt:.5f}, "
            f"difference = {difference:.12e}"
        )

    # Print final solution magnitudes for ALL time steps.
    print("\nFinal solution magnitudes:")

    for dt, solution in zip(dt_values, final_solutions):
        print(
            f"dt = {dt:.5f}, "
            f"max |u| = {np.max(np.abs(solution)):.12e}"
        )

    # Each difference corresponds to the larger of the two time steps.
    dt_pairs = np.array(dt_values[:-1])

    print("\nTime convergence orders:")
    print_orders("dt", dt_pairs, differences)

    return dt_pairs, np.array(differences)


if __name__ == "__main__":

    print("Space convergence (expected order: 2)")
    space_convergence(green_func)

    print("\nTime convergence (expected order: 1)")
    time_convergence(green_func)