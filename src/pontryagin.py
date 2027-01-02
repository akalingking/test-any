import numpy as np
import matplotlib.pyplot as plt
import plot

def integrate_rk4(fun, t_span, y_0, t_grid)-> np.ndarray:
    """ Fourth-order Runge-Kutta integration of an ODE system.
        dy/dt = fun(t, y), with initial condition y(t_span[0]) = y_0.
        Computes four intermediate slopes (k1, k2, k3, k4) to 
        estimate the state at the next time step.
        y_{n+1} = y_n + dt/6 * (k1 + 2*k2 + 2*k3 + k4)
    """
    t_start, t_end = map(float, t_span)
    t_grid = np.asarray(t_grid, dtype=float)
    state = np.asarray(y_0, dtype=float)

    if t_end <= t_start:
        raise ValueError("t_span must have an increasing interval")
    if t_grid.ndim != 1 or t_grid.size == 0:
        raise ValueError("t_grid must be a non-empty one-dimensional sequence")
    if np.any(np.diff(t_grid) < 0) or t_grid[0] < t_start or t_grid[-1] > t_end:
        raise ValueError("t_grid must be ordered and lie within t_span")

    values = []
    current_time = t_start
    for t in t_grid:
        step = t - current_time
        if step > 0:
            k1 = np.asarray(fun(current_time, state), dtype=float)
            k2 = np.asarray(fun(current_time + step / 2, state + step * k1 / 2), dtype=float)
            k3 = np.asarray(fun(current_time + step / 2, state + step * k2 / 2), dtype=float)
            k4 = np.asarray(fun(t, state + step * k3), dtype=float)
            state = state + step * (k1 + 2 * k2 + 2 * k3 + k4) / 6
            current_time = t
        values.append(state.copy())

    return np.asarray(values).T


def integrate_trapezoid(values, t_grid) -> float:
    """ Approximate an integral on a discrete grid using the trapezoidal rule.
        Each interval contribution is
        0.5 * (t_{n+1} - t_n) * (f(t_n) + f(t_{n+1})).
        int_0^T f(t) dt ≈ sum_{i=0}^{N-1} 0.5 * (t_{i+1} - t_i) * (f(t_i) + f(t_{i+1}))
    """
    values = np.asarray(values, dtype=float)
    t_grid = np.asarray(t_grid, dtype=float)
    if values.ndim != 1 or t_grid.ndim != 1 or values.size != t_grid.size:
        raise ValueError("values and t_grid must be one-dimensional arrays of equal length")
    return np.sum(0.5 * np.diff(t_grid) * (values[:-1] + values[1:]))


def find_root_bisection(func, a, b, xtol=2e-12, maxiter=100) -> float:
    fa = func(a)
    fb = func(b)
    if fa == 0.0:
        return a
    if fb == 0.0:
        return b
    if fa * fb > 0.0:
        raise ValueError("f(a) and f(b) must have opposite signs")
    for _ in range(maxiter):
        midpoint = (a + b) / 2.0
        fm = func(midpoint)
        if fm == 0.0 or (b - a) / 2.0 <= xtol:
            return midpoint
        if fa * fm > 0.0:
            a = midpoint
            fa = fm
        else:
            b = midpoint
            fb = fm
    raise RuntimeError("Maximum number of iterations exceeded")


def target_system(t, y):
    """ Return the state and costate equations.
        For
            J[u] = \min_u [
                int_0^T (1/2) u^2 dt
                + (1/2) w_T (x(T) - x_T)^2
            ]
            dx/dt = u
        the Hamiltonian is
            H(x, u, lambda) = (1/2) u^2 + lambda u.
        The constrained optimal control is u* = clip(-lambda, -0.8, 0.8),
        so the integrated system is [dx/dt, dlambda/dt] = [u*, 0].
    """
    x, lam = y
    u_star = np.clip(-lam, -0.8, 0.8)
    dx_dt = u_star
    dlam_dt = 0.0
    return [dx_dt, dlam_dt]


def main():
    """ PMP using the analytical solution for the bounded control problem
        using the Runge-Kutta integrator to simulate the system dynamics.
    """
    x_0 = 0.0
    x_T = 1.0
    u_min = -0.8
    u_max = 0.8
    terminal_weight = 50.0
    T = 5.0
    N_t = 200
    t_grid = np.linspace(0, T, N_t + 1)

    def rollout(lambda_initial):
        y_0 = [x_0, lambda_initial]
        solution_y = integrate_rk4(target_system, [0, T], y_0, t_grid=t_grid)
        x = solution_y[0]
        lam = solution_y[1]
        u = np.clip(-lam, u_min, u_max)

        # H = 0.5*u^2 + lambda*u, with terminal penalty Phi.
        # The transversality condition is lambda(T) = dPhi/dx(T).
        lambda_terminal = terminal_weight * (x[-1] - x_T)
        residual = lambda_initial - lambda_terminal
        return x, u, lam, residual

    def residual(lambda_initial):
        return rollout(lambda_initial)[3]

    lambda_star = find_root_bisection(residual, -20.0, 20.0)

    solution_y = integrate_rk4(
        target_system,
        [0, T],
        [x_0, lambda_star],
        t_grid=t_grid,
    )
    x = solution_y[0]
    lam = solution_y[1]
    u = np.clip(-lam, u_min, u_max)

    # Analytical solutions
    u_star = np.clip(-lambda_star, u_min, u_max)
    x_exact = x_0 + u_star * t_grid
    lam_exact = np.full_like(t_grid, lambda_star)
    u_exact = np.full_like(t_grid, u_star)

    # Calculate running and terminal cost.
    running_cost = 0.5 * integrate_trapezoid(u**2, t_grid)
    terminal_cost = 0.5 * terminal_weight * (x[-1] - x_T) ** 2
    J = running_cost + terminal_cost

    print(f"Initial state: {x_0:.4f}")
    print(f"Terminal state: {x[-1]:.8f}")
    print(f"Optimal costate: {lam[0]:.4f}")
    print(f"Optimal control: {u[0]:.4f}")
    print(f"Running cost: {running_cost:.4f}")
    print(f"Terminal cost: {terminal_cost:.4f}")
    print(f"Objective value: {J:.4f}")
    print(f"Final state: {x[-1]:.4f} (target: {x_T:.4f})")

    # Plot the results
    plot.state_trajectory(t_grid, x, x_exact, x_T)  
    plot.costate_trajectory(t_grid, lam, lam_exact)
    plot.optimal_control(t_grid, u, u_exact)
    J_increments = 0.5 * np.diff(t_grid) * (u[:-1]**2 + u[1:]**2) / 2.0
    J_increments[-1] += 0.5 * terminal_weight * (x[-1] - x_T) ** 2
    J_cumulative = np.concatenate(([0.0], np.cumsum(J_increments)))
    plot.running_cost(t_grid, J_cumulative)

if __name__ == "__main__":
    main()
