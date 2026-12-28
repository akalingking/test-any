import numpy as np
import matplotlib.pyplot as plt
from scipy.optimize import minimize, fsolve
from scipy.stats import t as student_t
import plot

def lagrangian(y, dydx, dx):
    # Integration of the Lagrangian
    integrand = y * np.sqrt(1 + dydx**2)
    return np.sum(integrand) * dx


def action_functional(y_interior, y_min, y_max, dx):
    # Approximate the action J[y] = int_a^b L(y, y') dx 
    # The optimizer only varies interior points,
    # the boundary values remain fixed.
    y = np.concatenate(([y_min], y_interior, [y_max]))
    # Midpoint values and finite differences
    # form a left Riemann-style integrand.
    y_mid = 0.5 * (y[:-1] + y[1:])
    dydx = (y[1:] - y[:-1]) / dx
    return lagrangian(y_mid, dydx, dx)

def boundary_conditions(params, y_min, y_max):
    # Solve the Euler-Lagrange boundary-value equations for catenary parameters.
    C, A = params
    # Calculate the boundary endpoints of the curve held at both ends.
    return [
        C * np.cosh(-A / C) - y_min, 
        C * np.cosh((1 - A) / C) - y_max
    ]

def run_euler_lagrange(N_x, N_y, x_min, x_max, y_min, y_max):
    # Create a uniform mesh over [x_min, x_max] and 
    # keep the endpoint heights fixed.
    x_grid = np.linspace(x_min, x_max, N_x)
    dx = x_grid[1] - x_grid[0]

    #y_min, y_max = 1.0, 1.5
    y_grid = np.linspace(y_min, y_max, N_y)
    y_grid_interior = y_grid[1:-1]

    result = minimize(
        action_functional, y_grid_interior, 
        args=(y_min, y_max, dx), method="BFGS"
    )
    
    y_numerical = np.concatenate(([y_min], result.x, [y_max]))
    
    # Solve analytical value
    # 0.8 and 0.2 are used as initial guesses for the boundary_conditions()
    C, A = fsolve(boundary_conditions, [0.8, 0.2], args=(y_min, y_max))
    y_analytical = C * np.cosh((x_grid - A) / C)

    # Compare objective values, then visualize all three candidate curves.
    print("Euler-Lagrange Eq. J[y]")
    print(f"- Analytical: {action_functional(y_analytical[1:-1], y_min, y_max, dx):.6f}")
    print(f"- Numerical: {action_functional(result.x, y_min, y_max, dx):.6f}")
    print(f"- Straight Line: {action_functional(y_grid[1:-1], y_min, y_max, dx):.6f}")

    plot.euler_lagrange(x_grid, y_grid, y_analytical, y_numerical, y_min, y_max)

    return (x_grid, y_numerical, dx, result)


def run_montecarlo(N_m, x, y, y_min, y_max, dx, result):
    N_sine_modes = 8
    rng = np.random.default_rng(42)
    normalized_x = (x - x[0]) / (x[-1] - x[0])
    mode_numbers = np.arange(1, N_sine_modes + 1)
    sine_modes = np.sin(np.pi * np.outer(normalized_x, mode_numbers))
    coefficients = rng.normal(size=(N_m, N_sine_modes)) / mode_numbers**2
    perturbations = 0.1 * (coefficients @ sine_modes.T)

    # The sine basis vanishes at both endpoints; clear floating-point residue explicitly.
    perturbations[:, 0] = 0.0
    perturbations[:, -1] = 0.0
    y_paths = y + perturbations

    trial_values = np.array([
        action_functional(trial_path[1:-1], y_min, y_max, dx)
        for trial_path in y_paths
    ])

    numerical_value = action_functional(result.x, y_min, y_max, dx)
    value_differences = trial_values - numerical_value

    lower_value_trials = np.count_nonzero(trial_values < numerical_value - 1e-10)
    best_trial_delta = np.min(value_differences)
    mean_difference = np.mean(value_differences)
    standard_error = np.std(value_differences, ddof=1) / np.sqrt(N_m)
    t_critical = student_t.ppf(0.975, df=N_m - 1)
    ci_lower = mean_difference - t_critical * standard_error
    ci_upper = mean_difference + t_critical * standard_error

    print(f"\nMontecarlo")
    print(f"- Converged: {result.success}")
    print(f"- Monte Carlo lower-J trials: {lower_value_trials}/{N_m}")
    print(f"- Best Monte Carlo J minus numerical J: {best_trial_delta:.3e}")
    print(f"- Mean J difference: {mean_difference:.3e}")
    print(f"- Standard error: {standard_error:.3e}")
    print(f"- 95% CI for mean J difference: [{ci_lower:.3e}, {ci_upper:.3e}]")

    plot.montecarlo(x, y_paths, y_min, y_max)
    plot.confidence_interval(value_differences, mean_difference, ci_lower, ci_upper)


def main():
    # Number of grids for state value
    N_x = 50
    # State value endpoints    
    x_min, x_max = 0, 1
    # Number of grids for objective value
    N_y = 50
    # Objective value endpoints
    y_min, y_max = 1.0, 1.5
    # Number of Montecarlo paths
    N_m = 1_000 
    
    X, Y, dx, result = run_euler_lagrange(
        N_x, N_y, x_min, x_max, y_min, y_max
    )
    
    run_montecarlo(
        N_m, X, Y, y_min, y_max, dx, result
    )


if __name__ == "__main__":
    main()
