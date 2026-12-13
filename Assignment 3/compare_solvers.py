
import numpy as np
import matplotlib.pyplot as plt

import Assignment2 as fd           # finite-difference solver
import greenfuncsolver as gf       # Green's-function solver


mu = 3.0                                         
n  = 5000                                       
dt = 0.001                                         
tf = 2.0                                          
u_fn = lambda x: 0.5 * np.cos(np.pi * x / 2)      # initial condition


x = np.linspace(-1, 1, n + 1)

# Finite-difference solver (copy: it overwrites the endpoints of its input)
x_fd, t_fd, max_u_fd, u_fd = fd.solve_pde(u_fn(x).copy(), mu, n, dt, tf)

# Green's-function solver
x_gf, t_gf, hist_gf = gf.solve_pde(u_fn(x).copy(), mu, n, dt, tf, gf.green_func)
u_gf = hist_gf[-1]

# Final-time comparison
diff = u_gf - u_fd
print(f"mu = {mu}, n = {n}, dt = {dt}, tf = {tf}")
print(f"max u_FD = {np.max(np.abs(u_fd)):.8f}")
print(f"max u_Greens = {np.max(np.abs(u_gf)):.8f}")
print(f"max u_greens - u_fd = {np.max(np.abs(diff)):.3e}")

# Max-over-x comparison at every time the Green's solver saved
idx = np.rint(np.array(t_gf) / dt).astype(int)    # matching FD time indices
max_gf = np.array([s.max() for s in hist_gf])
max_diff = np.abs(max_gf - max_u_fd[idx])
print(f"max over time of max u_Greens - max u_fd = {max_diff.max():.3e}")

# Plots
fig, ax = plt.subplots(1, 2, figsize=(10, 4.2), constrained_layout=True)

ax[0].plot(x, u_fd, label="Finite difference")
ax[0].plot(x, u_gf, "--", label="Green's function")
ax[0].set_xlabel(r"$x$"); ax[0].set_ylabel(r"$u(x,t_f)$")
ax[0].set_title("Final profiles"); ax[0].legend(); ax[0].grid(alpha=0.5)

ax[1].plot(t_fd, max_u_fd, label="Finite difference")
ax[1].plot(t_gf, max_gf, "o", markersize=3, label="Green's function")
ax[1].set_xlabel(r"$t$")
ax[1].set_ylabel(r"$\max \; u$")
ax[1].set_title("Maximum of $u$ over time")
ax[1].legend()
ax[1].grid(alpha=0.5)

fig.savefig("compare_solvers.png", dpi=300)
