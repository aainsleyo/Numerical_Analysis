# Numerical Analysis Projects

Two graduate numerical analysis assignments from Ontario Tech University. The projects use Python to study how grid spacing, time stepping, and floating-point arithmetic affect numerical accuracy.

## Assignment 1 · Finite differences and Picard iteration

- **Finite differences.** Compared forward, backward, and central approximations to the derivative of a smooth periodic function. Forward and backward differences showed first-order convergence, while central differences showed second-order convergence in the range where truncation error dominated.
- **Picard iteration.** Approximated the solution of a nonlinear initial-value problem using grid-based Picard iteration with trapezoidal quadrature. Compared the numerical solution with the exact solution to measure how error changed as the grid was refined.

[Assignment 1 report](Assignment%201/NA_Assignment1.pdf) · [Finite-difference code](Assignment%201/finitedifferencing.py) · [Picard iteration code](Assignment%201/picard.py)

## Assignment 2 · Nonlinear heat equation

Analyzed the linear stability of the zero solution and simulated the nonlinear heat equation with zero Dirichlet boundary conditions. The scheme treats diffusion implicitly and the nonlinear reaction term explicitly. It reuses the same LU factorization at each time step. The grid refinement tests showed approximately second-order convergence in space and first-order convergence in time.

[Assignment 2 report](Assignment%202/NA_Assignment2%20%282%29.pdf) · [Solution plots](Assignment%202/Numerical%20Analysis/Heat_Eq_Solns.pdf) · [Spatial convergence](Assignment%202/Numerical%20Analysis/Space_Convergence.pdf) · [Temporal convergence](Assignment%202/Numerical%20Analysis/Time_Convergence.pdf) · [Solver and convergence code](Assignment%202/matrix_solve.py)

## Running the code

From the repository root, install the dependencies and run the script for the experiment you want to reproduce.

```bash
python -m pip install numpy scipy matplotlib
python "Assignment 1/finitedifferencing.py"
python "Assignment 1/picard.py"
python "Assignment 2/matrix_solve.py"
```

For a quick run, reduce the upper limit of `grid_sizes` in `finitedifferencing.py` and shorten the 3,600-second time limit in `picard.py`. The default finite-difference sweep uses grids that can exceed available memory. Run `matrix_solve.py` from the repository root so it can find the figure output folder.

The Assignment 2 source file credits the original solver. My contribution was the spatial and temporal convergence tests.
