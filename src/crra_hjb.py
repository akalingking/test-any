import matplotlib.pyplot as plt
import numpy as np
from pathlib import Path
import warnings

# Model Parameters
r = 0.03      # Risk-free rate
mu = 0.08     # Risky asset expected return
sigma = 0.20  # Volatility
gamma = 2.0   # CRRA relative risk aversion (gamma != 1)

# Wealth Grid
N_w = 150
w_min, w_max = 0.2, 3.0
w_grid = np.linspace(w_min, w_max, N_w)
dw = w_grid[1] - w_grid[0]

# Time grid
T = 1.0       # Time horizon (years)
N_t = 3000    # Number of time steps
dt = T / N_t  # Size of time step
t_grid = np.linspace(0.0, T, N_t + 1)

def run_cfl_diagnostic() -> bool:
    # Run a Courant-Friedrichs-Lewy (CFL) diagnostic by estimating 
    # bounds for the corresponding explicit upwind/central advection-diffusion
    # stencil. Note that this is a grid-based diagnostic only, the HJB
    # opt                                                                                                                                                       imization uses analytic CRRA derivatives, not that spatial stencil.
    retval = False
    Vw_cfl = np.clip(w_grid ** (-gamma), -1e6, 1e6)
    Vww_cfl = np.clip(-gamma * w_grid ** (-gamma - 1.0), -1e6, -1e-12)
    theta_cfl = -((mu - r) / sigma**2) * (Vw_cfl / (w_grid * Vww_cfl))
    theta_cfl = np.nan_to_num(
        theta_cfl,
        nan=(mu - r) / (gamma * sigma**2),
        posinf=3.0,
        neginf=-3.0,
    )
    theta_cfl = np.clip(theta_cfl, -3.0, 3.0)
    drift_cfl = np.clip(w_grid * (r + theta_cfl * (mu - r)), -1e3, 1e3)
    diffusion_cfl = np.clip(
        0.5 * w_grid**2 * theta_cfl**2 * sigma**2,
        0.0,
        1e6,
    )
    cfl_rate = np.max(np.abs(drift_cfl) / dw + 2.0 * diffusion_cfl / dw**2)
    dt_cfl_max = np.inf if cfl_rate == 0.0 else 1.0 / cfl_rate

    # Time steps chosen to satisfy the estimated CFL bound at the largest rate.
    if dt > dt_cfl_max:
        warnings.warn(
            f"Time step dt={dt:.6g} exceeds the estimated CFL bound "
            f"dt_max={dt_cfl_max:.6g}.",
            RuntimeWarning,
        )
    else:
        print(
            f"Passed CFL diagnostic: dt={dt:.6g}, dt_max={dt_cfl_max:.6g}, "
            f"dt/dt_max={dt / dt_cfl_max:.4f}"
        )
        retval = True
    return retval


def run_optimization(theta_0: float):
    # Optimal policy grid: theta*(t, W)
    theta_star = np.zeros((N_t, N_w))
    # Value function grid: V(t, W)
    V = np.zeros((N_t + 1, N_w))
    # Terminal Condition at t = T: U(W) = W^(1 - gamma) / (1 - gamma)
    V[-1, :] = (w_grid ** (1.0 - gamma)) / (1.0 - gamma)

    # 4. Backward Induction Loop (t = T - dt down to 0)
    for t in range(N_t - 1, -1, -1):
        # Replace non-finite values inherited from a previous step so
        # they cannot contaminate the current backward-induction calculation.
        V_next = np.nan_to_num(V[t + 1, :], nan=0.0, posinf=1e6, neginf=-1e6)
        
        # Bound the value function to a practical finite range.
        V_next = np.clip(V_next, -1e6, 1e6)

        # 1. Merton fixed policy does not vary because of deliverate use of exact derivatives.
        # CRRA terminal utility has exact power-law derivatives.
        # These derivatives are more stable than repeated finite differences.
        #Vw_fwd = np.clip(w_grid ** (-gamma), -1e6, 1e6)
        #Vw_bwd = Vw_fwd.copy()
        #Vw_cent = Vw_fwd.copy()

        # 2. Numerical finite difference using V_next
        # Calculate first and second derivatives of V from the next time
        # slice using finite differences. One-sided differences are used
        # at the wealth boundaries.
        Vw_fwd = np.empty(N_w)
        Vw_fwd[:-1] = (V_next[1:] - V_next[:-1]) / dw
        Vw_fwd[-1] = (V_next[-1] - V_next[-2]) / dw

        Vw_bwd = np.empty(N_w)
        Vw_bwd[0] = (V_next[1] - V_next[0]) / dw
        Vw_bwd[1:] = (V_next[1:] - V_next[:-1]) / dw

        Vw_cent = np.empty(N_w)
        Vw_cent[0] = (V_next[1] - V_next[0]) / dw
        Vw_cent[-1] = (V_next[-1] - V_next[-2]) / dw
        Vw_cent[1:-1] = (V_next[2:] - V_next[:-2]) / (2.0 * dw)

        Vww = np.empty(N_w)
        Vww[0] = (V_next[2] - 2.0 * V_next[1] + V_next[0]) / dw**2
        Vww[-1] = (V_next[-1] - 2.0 * V_next[-2] + V_next[-3]) / dw**2
        Vww[1:-1] = (V_next[2:] - 2.0 * V_next[1:-1] + V_next[:-2]) / dw**2

        # Clip values for stability
        Vw_fwd = np.clip(Vw_fwd, -1e6, 1e6)
        Vw_bwd = np.clip(Vw_bwd, -1e6, 1e6)
        Vw_cent = np.clip(Vw_cent, -1e6, 1e6)

        # Keep second-derivative curvature negative and finite.
        # This prevents division by zero or an extremely small positive curvature.
        Vww_safe = np.clip(Vww, -1e6, -1e-12)

        # Compute the FOC policy, then replace non-finite results
        # and enforce a realistic portfolio-share bound.
        theta = -((mu - r) / (sigma**2)) * (Vw_cent / (w_grid * Vww_safe))
        theta = np.nan_to_num(theta, nan=theta_0, posinf=3.0, neginf=-3.0)
        theta = np.clip(theta, -3.0, 3.0)
        theta_star[t, :] = theta

        # Bound the wealth drift before it enters the upwind derivative.
        drift = w_grid * (r + theta * (mu - r))
        drift = np.nan_to_num(drift, nan=0.0, posinf=1e3, neginf=-1e3)
        drift = np.clip(drift, -1e3, 1e3)
        Vw_upwind = np.where(drift >= 0, Vw_fwd, Vw_bwd)

        # Limit the diffusion term so squaring theta or wealth cannot
        # create overflow in the Hamiltonian.
        diffusion = 0.5 * (w_grid**2) * (theta**2) * (sigma**2)
        diffusion = np.nan_to_num(diffusion, nan=0.0, posinf=1e6, neginf=-1e6)
        diffusion = np.clip(diffusion, -1e6, 1e6)

        # Clean and clip the Hamiltonian before updating V.
        H = drift * Vw_upwind + diffusion * Vww_safe
        H = np.nan_to_num(H, nan=0.0, posinf=1e6, neginf=-1e6)
        H = np.clip(H, -1e6, 1e6)

        # Ensure the explicit backward step always remains finite.
        V[t, :] = np.clip(V_next + dt * H, -1e6, 1e6)

    # Store the HJB result for validation
    mid_idx = np.argmin(np.abs(w_grid - 1.0))
    filepath = Path(__file__).with_name("crra_hjb.npz")
    np.savez_compressed(
        filepath,
        r=r,
        mu=mu,
        sigma=sigma,
        gamma=gamma,
        T=T,
        w0=w_grid[mid_idx],
        w_grid=w_grid,
        t_grid=t_grid[:-1],
        theta_star=theta_star,
        theta_star_at_w0=theta_star[0, mid_idx],
        value_at_t0=V[0, :],
    )
    
    return (V, theta_star)


def main():
    #-------------------------------------------
    # Search for the optimal control using HJB
    # Returns optimized V_t(t,W) and \theta^*()
    #-------------------------------------------
    assert run_cfl_diagnostic()

    #--------------------------------------------------------
    # Calculate baseline theoretical values as initial value
    # theta* = (mu - r) / (gamma * sigma^2)
    theta_analytical = (mu - r) / (gamma * sigma**2)

    # Analytical Closed-Form Value Function at t = 0
    # f(t) = exp((1 - gamma) * (r + (mu - r)^2 / (2 * gamma * sigma^2)) * (T - t))
    rate_adj = (1.0 - gamma) * (r + ((mu - r) ** 2) / (2.0 * gamma * (sigma**2)))
    f_0 = np.exp(rate_adj * T)
    V_analytical = f_0 * (w_grid ** (1.0 - gamma)) / (1.0 - gamma)
    #--------------------------------------------------------

    # Search for the optimized V and theta numerically
    # V represents the maximum expected utility
    V, theta_star = run_optimization(theta_analytical)
   
    # Note that with higher gamma, the expected utility is negative
    # This is not a minimization argmin is only used to find the 
    # index value closest to wealth=1.0 (least negative)
    mid_idx = np.argmin(np.abs(w_grid - 1.0))
    print(f"\nAt t=0, W={w_grid[mid_idx]:.2f}:")
    print(f" -Analytical Optimal Share (theta*): {theta_analytical*100:.2f}%")
    print(f" -Numerical Optimal Share (theta*):  {theta_star[0, mid_idx]*100:.2f}%")
    print(f" -Analytical Value Function V(t=0, w): {V_analytical[mid_idx]:.6f}")
    print(f" -Numerical Value Function V(t=0, w):  {V[0, mid_idx]:.6f}")
    print("\n")
    
    
    #----------------------------------------------------------------
    # Plot V(t,w)
    image_path = "./figures/"
    X, Y = np.meshgrid(w_grid, t_grid[:-1])
    Z_a = V[:-1, :]
    assert np.shape(X) == np.shape(Y) == np.shape(Z_a), "Meshgrid and value function shapes must match."    
    fig = plt.figure(figsize=(5,4))
    ax1 = fig.add_subplot(1, 1, 1, projection="3d")
    _ = ax1.plot_surface(X, Y, Z_a, cmap="viridis", edgecolor="none", alpha=0.95)
    ax1.set_title("CRRA Utility", fontsize=8, weight="bold", pad=10)
    ax1.set_xlabel("Wealth $\\Delta w$", fontsize=7)
    ax1.set_ylabel("Time $\\Delta t$", fontsize=7)
    ax1.set_zlabel("$V(t,w)$", fontsize=7, labelpad=-2)
    ax1.invert_xaxis()
    ax1.tick_params(axis='both', which='major', labelsize=6) 
    ax1.view_init(elev=30, azim=320)
    plt.tight_layout()
    plt.savefig(image_path + "crra_hjb_value_3d.png")

    # Plot theta*(t,W)
    X, Y = np.meshgrid(w_grid, t_grid[:-1])
    Z_a = theta_star[:, :]
    assert np.shape(X) == np.shape(Y) == np.shape(Z_a), "Meshgrid and value function shapes must match."    
    fig = plt.figure(figsize=(5,4))
    ax1 = fig.add_subplot(1, 1, 1, projection="3d")
    _ = ax1.plot_surface(X, Y, Z_a, cmap="viridis", edgecolor="none", alpha=0.95)
    ax1.set_title("CRRA Utility", fontsize=8, weight="bold", pad=10)
    ax1.set_xlabel("Wealth $\\Delta w$", fontsize=7)
    ax1.set_ylabel("Time $\\Delta t$", fontsize=7)
    ax1.set_zlabel("$\\theta^*(t,w)$", fontsize=7, labelpad=-2)
    ax1.invert_xaxis()
    ax1.tick_params(axis='both', which='major', labelsize=6) 
    ax1.view_init(elev=30, azim=320)
    plt.tight_layout()
    plt.savefig(image_path + "crra_hjb_theta_3d.png")

    # Plot V(t,w) in 2d
    _, ax = plt.subplots(1, 1, figsize=(5,4))
    for i in range(N_w):
        ax.plot(t_grid, V[:, i])
    ax.set_title(r"CRRA Value, $V(t,w)$", fontsize=8, weight="bold")
    ax.set_xlabel(r"$\Delta t$", fontsize=7)
    ax.set_ylabel(r"$V(t,w)$", fontsize=7)
    ax.tick_params(axis='both', which='major', labelsize=6) 
    ax.grid(":", alpha=0.5)
    plt.tight_layout()
    plt.savefig("./figures/crra_hjb_value_2d.png")

    # Plot theta in 2d
    _, ax = plt.subplots(1, 1, figsize=(5,4))
    for i in range(N_w):
        ax.plot(t_grid[:-1], theta_star[:, i])
    ax.set_title(r"CRRA $\theta^*(t,w)$", fontsize=8, weight="bold")
    ax.set_xlabel(r"$\Delta t$", fontsize=7)
    ax.set_ylabel(r"$\theta^*(t,w)$", fontsize=7)
    ax.tick_params(axis='both', which='major', labelsize=6) 
    ax.grid(":", alpha=0.5)
    plt.tight_layout()
    plt.savefig("./figures/crra_hjb_theta_2d.png")
    #----------------------------------------------------------------


if __name__ == "__main__":
    main()
