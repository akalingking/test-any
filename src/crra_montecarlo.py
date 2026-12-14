import matplotlib.pyplot as plt
import numpy as np
from pathlib import Path

# This is the reference start wealth value at t0 from the HJB optimization
w0 = np.NAN
r = np.NAN
mu = np.NAN
sigma = np.NAN
gamma = np.NAN
T = np.NAN
hjb_w_grid = None
hjb_t_grid = None
hjb_theta_star = None
hjb_value_at_t0 = None

#-------------------------------------------------------
# Load Pre-calculated HJB data
policy_path = Path(__file__).with_name("crra_hjb.npz")
if not policy_path.exists():
    hjb_script = Path(__file__).with_name("crra_hjb.py")
    raise FileNotFoundError(
        f"HJB policy file not found: {policy_path}. "
        f"Run {hjb_script} first to generate it."
    )

with np.load(policy_path) as hjb_result:
    r = float(hjb_result["r"])
    mu = float(hjb_result["mu"])
    sigma = float(hjb_result["sigma"])
    gamma = float(hjb_result["gamma"])
    T = float(hjb_result["T"])
    w0 = float(hjb_result["w0"])
    hjb_w_grid = hjb_result["w_grid"]
    hjb_t_grid = hjb_result["t_grid"]
    hjb_theta_star = hjb_result["theta_star"]
    hjb_value_at_t0 = hjb_result["value_at_t0"]

# Check for dimensions
if hjb_theta_star.shape != (hjb_t_grid.size, hjb_w_grid.size):
    raise ValueError("HJB policy shape does not match the saved time and wealth grids.")    
if hjb_value_at_t0.shape != hjb_w_grid.shape:
    raise ValueError("HJB value-at-t0 shape does not match the wealth grid.")
#-------------------------------------------------------

def crra_utility(wealth, gamma):
    if gamma == 1.0:
        return np.log(wealth)
    return wealth ** (1.0 - gamma) / (1.0 - gamma)

#-------------------------------------------------------------------
# 1. Calculate analytical theta*
theta_analytical = (mu - r) / (gamma * sigma**2)

# 2. Calculate analytical V(t=0, w0)
# Time dependent multiplier (f0) in the closed form Merton value function
# evaluated at the start of trading horizon
# f(t) = exp((1 - gamma) * (r + (mu - r)^2 / (2 * gamma * sigma^2)) * (T - t))
# Growth rate under the optimal risky asset allocation
growth_rate_adj = (1.0 - gamma) * (
    r + ((mu - r) ** 2) / (2.0 * gamma * (sigma**2))
)
f0 = np.exp(growth_rate_adj * T)
# Calculate theoretical V(t=0, w0)
V0_analytical = f0 * crra_utility(w0, gamma)
#-------------------------------------------------------------------


def run_mc_for_theta_star(N_m=5000, N_theta=300):
    #-----------------------------------------------------
    # Monte Carlo: Optimal control, theta
    #-----------------------------------------------------
    mc_paths = N_m
    # Antithetic sampling, original 50k and the negative complement
    z_half = np.random.standard_normal(mc_paths)
    z = np.concatenate([z_half, -z_half])

    theta_grid = np.linspace(0.0, 1.50, N_theta+1)
    mc_utilities = np.empty_like(theta_grid)
    mc_standard_errors = np.empty_like(theta_grid)

    # Monte Carlo loop 1: Search for the optimal policy/control/utility
    # For every fixed allocation theta, simulate terminal wealth outcomes using
    # the same antithetic-normal shocks. This common-shock comparison makes
    # neighboring policy-grid estimates less sensitive to random noise.
    # Calculates only the terminal values
    for i, theta in enumerate(theta_grid):
        # Exact terminal value for a fixed allocation under geometric Brownian motion.
        terminal_wealth = w0 * np.exp(
            (r + theta * (mu - r) - 0.5 * (theta * sigma)**2) * T
            + theta * sigma * np.sqrt(T) * z
        )
        # V(t=T, W)
        terminal_utility = crra_utility(terminal_wealth, gamma)

        # Estimate expected terminal utility and its Monte Carlo standard error.
        mc_utilities[i] = np.mean(terminal_utility)
        mc_standard_errors[i] = np.std(terminal_utility) / np.sqrt(z.size)


    # Select the fixed allocation with the largest empirical expected utility.
    mc_optimal_idx = np.argmax(mc_utilities)
    mc_theta_star = theta_grid[mc_optimal_idx]
    mc_opt_utility = mc_utilities[mc_optimal_idx]
    mc_opt_se = mc_standard_errors[mc_optimal_idx]

    print(f"\nrun_mc_for_theta_star:")
    print(f"Analytical theta: {theta_analytical:.6f}")
    print(f"MC theta*: {mc_theta_star:.6f}")
    print(f"Standard Error: {mc_opt_se:.6f}")

    # Plot
    image_path = "./figures/"
    _, ax = plt.subplots(1, 1, figsize=(5, 4))
    ax.set_title(r"MonteCarlo Optimal Control, $\theta^*$", fontsize=8, fontweight="bold")
    ax.plot(theta_grid, mc_utilities, lw=2,\
        label=r"MC $\theta^*$")
    ax.axvline(mc_theta_star, color="blue", linestyle="-",\
        label=f"MC optimum: {mc_theta_star * 100:.2f}%")
    ax.axvline(theta_analytical, color="orange", \
        linestyle="--", label=f"Analytical: {theta_analytical * 100:.2f}%")
    ax.set_xlabel(r"$\Delta\,\theta$", fontsize=7)
    ax.set_ylabel(r"$V(t=T, W)$", fontsize=7)
    ax.grid(True, alpha=0.3)
    ax.tick_params(axis='both', which='major', labelsize=6) 
    ax.legend(loc="best", fontsize=6)
    plt.tight_layout()
    plt.savefig(image_path + "crra_mc_theta_star.png")
    #plt.show()

    return mc_theta_star


def run_mc_for_value(N_m, N_t, theta_mc_opt):
    # Calculate initial theta at w0 from the optima
    hjb_initial_theta = np.interp(w0, hjb_w_grid, hjb_theta_star[0, :])
    mc_t_grid = np.linspace(0.0, T, N_t + 1)
    dt = T / N_t
    
    z_half_paths = np.random.standard_normal((N_t, N_m // 2))
    path_shocks = np.concatenate([z_half_paths, -z_half_paths], axis=1)

    mc_wealth = np.full((N_m, N_t + 1), w0)
    mc_theta = np.empty((N_m, N_t + 1))
    # Set initial control to the HJB-optimal allocation at t=0 and w=w0.
    mc_theta[:, 0] = hjb_initial_theta

    #------------------------------------------------------------------------------------------------
    # Optional benchmark to compare terminal value of the MonteCarlo simulation, does not validate hjb
    fixed_wealth = np.full((N_m, N_t + 1), w0)
    # Another optional benchmark to compare terminal value of the MonteCarlo simulation, does not validate hjb
    rf_wealth = np.full((N_m, N_t + 1), w0)
    #------------------------------------------------------------------------------------------------
    
    # Monte Carlo loop 2:
    # Each iteration advances every wealth and control path by one small time
    # increment. It produces the full trajectories, not only terminal outcomes.
    for t in range(N_t):
        # Find time index using the last HJB policy time slice at or before this 
        # simulation time. The min() caps that index at the final available policy
        # row, since the saved policy grid may not include a row at the terminal time.
        time_index = min(
            np.searchsorted(hjb_t_grid, mc_t_grid[t], side="right") - 1,
            hjb_t_grid.size - 1,
        )
        
        # State-dependent control: each path uses the allocation associated
        # with its current wealth and corresponding HJB time slice.
        mc_theta_current = np.interp(
            mc_wealth[:, t], 
            hjb_w_grid, 
            hjb_theta_star[time_index, :]
        )

        # Forward GBM update under the state-dependent HJB policy.
        mc_wealth[:, t + 1] = mc_wealth[:, t] * np.exp(
                (r + mc_theta_current * (mu - r)
                - 0.5 * (mc_theta_current * sigma)**2) * dt
                + mc_theta_current * sigma * np.sqrt(dt) * path_shocks[t]
            )

        mc_theta[:, t + 1] = mc_theta_current

        # We calculate two MC bencmarks for sanity check
        # Benchmark 1: Optimal fixed allocation at every step.
        fixed_wealth[:, t + 1] = fixed_wealth[:, t] * np.exp(
                (r + theta_mc_opt * (mu - r)
                    - 0.5 * (theta_mc_opt * sigma)**2) * dt
                + theta_mc_opt * sigma * np.sqrt(dt) * path_shocks[t]
            )

        # Benchmark 2: Deterministic wealth growth with no risky allocation.
        rf_wealth[:, t + 1] = rf_wealth[:, t] * np.exp(
                (r - 0.5 * sigma**2 * 0.0) * dt
            )
    mc_utility = crra_utility(mc_wealth, gamma)
    fixed_utility = crra_utility(fixed_wealth, gamma)
    rf_utility = crra_utility(rf_wealth, gamma)

    print("\nrun_mc_for_value:")
    print(f"- MC V(t=T, W): {np.mean(mc_utility[:, -1]):.6f}")
    print(f"- Fixed-share V(t=T, W): {np.mean(fixed_utility[:, -1]):.6f}")
    print(f"- Risk-free V(t=T, W): {np.mean(rf_utility[:, -1]):.6f}")
    print(
        "\nMC terminal wealth percentiles: "
        f"10%={np.percentile(mc_wealth[:, -1], 10):.6f}, "
        f"50%={np.percentile(mc_wealth[:, -1], 50):.6f}, "
        f"90%={np.percentile(mc_wealth[:, -1], 90):.6f}"
    )

    image_path = "./figures/"
    _, ax = plt.subplots(1, 1, figsize=(5, 4))
    ax.set_title("CRRA Monte Carlo Wealth Paths", fontsize=8, fontweight="bold")
    sample_count = min(50, N_m)
    ax.plot(mc_t_grid, mc_wealth[:sample_count].T, color="blue", alpha=0.12)
    mc_wealth_mean = np.mean(mc_wealth, axis=0)
    ax.plot(mc_t_grid, mc_wealth_mean, color="red", linewidth=2.5, label="Mean wealth")
    ax.scatter(mc_t_grid[-1], mc_wealth_mean[-1], label=f"$W_\mu={mc_wealth_mean[-1]:.3f}$ at $t=T$")
    ax.set_xlabel("Time $\\Delta t$", fontsize=7)
    ax.set_ylabel("Wealth", fontsize=7)
    ax.grid(True, alpha=0.3)
    ax.tick_params(axis='both', which='major', labelsize=6) 
    ax.legend(loc="best", fontsize=6)
    plt.tight_layout()
    plt.savefig(image_path + "crra_mc_wealth_paths_montecarlo.png")
    

    _, ax = plt.subplots(1, 1, figsize=(5, 4))
    ax.set_title("Monte Carlo Optimal Control $\\theta^*$", fontsize=8, fontweight="bold")
    ax.plot(mc_t_grid, mc_theta[:sample_count].T * 100, \
        color="purple", alpha=0.12)
    ax.plot(mc_t_grid, np.mean(mc_theta, axis=0) * 100, \
        color="red", linewidth=2.5, label="Mean Control Policy")
    ax.axhline(theta_analytical * 100, color="orange", \
        linestyle="--", linewidth=2, label=f"Analytical: {theta_analytical * 100:.2f}%")
    ax.set_xlabel(r"Time $\Delta t$", fontsize=7)
    ax.set_ylabel(r"Risky Allocation, $\theta$ (%)",fontsize=7)
    ax.grid(True, alpha=0.3)
    ax.tick_params(axis='both', which='major', labelsize=6) 
    ax.legend(loc="best", fontsize=6)
    plt.tight_layout()
    plt.savefig(image_path + "crra_mc_control_paths_montecarlo.png")    

    return mc_utility, mc_wealth


def main():
    np.random.seed(42)

    #global r, mu, sigma, gamma, T
    #global w0, hjb_w_grid, hjb_t_grid, hjb_theta_star, hjb_value_at_t0

    #--------------------------------------------------------------------------------
    # Load the policy and matching model/grid data generated by the HJB optimization
    #--------------------------------------------------------------------------------

    # Montecarlo to search of theta*
    theta_mc_opt = run_mc_for_theta_star()

    # Montecarlo to search of V(t,w)
    N_m = 5000 # Montecarlo paths
    N_t = 252*2  # Time steps
    #mc_wealth = run_mc_for_value(N_m, N_t, theta_mc_opt)
    #mc_utility = crra_utility(mc_wealth, gamma)
    mc_utility, mc_wealth = run_mc_for_value(N_m, N_t, theta_mc_opt)


    # 6. Comparison output
    mc_terminal_utility = mc_utility[:, -1]
    # average terminal utility for each antithetic pair
    mc_pair_utilities = 0.5 * (
            mc_terminal_utility[:N_m // 2] 
            + mc_terminal_utility[N_m // 2:]
        )

    # MC estimate of E[U(t=T,W)] which is done forward steps. 
    # The validation compares this with the HJB V(t=0,W) which is solved by
    # backward induction.
    mc_mean_terminal_utility = np.mean(mc_terminal_utility)
    mc_se_terminal_utility = (
        np.std(mc_pair_utilities, ddof=1) / np.sqrt(mc_pair_utilities.size)
    )

    # Confidence interval at 95%
    mc_confidence_interval = (
        mc_mean_terminal_utility 
        + np.array([-1.96, 1.96]) * mc_se_terminal_utility
    )

    # Note that hjb runs backward and MC runs foreward
    hjb_value_at_w0 = np.interp(w0, hjb_w_grid, hjb_value_at_t0)
    #hjb_initial_share = np.interp(w0, hjb_w_grid, hjb_theta_star[0, :])
    mc_to_hjb_value_error = mc_mean_terminal_utility - hjb_value_at_w0
    mc_to_hjb_value_error_ci = mc_confidence_interval - hjb_value_at_w0

    print("\nMonteCarlo-HJB Comparisons:")    
    print(f"$V(t=0, w0)$ at w0={w0:.2f}:")
    print(f"- HJB: {hjb_value_at_w0:.6f}")
    print(f"- Analytical: {V0_analytical:.6f}")
    print(f"- Montecarlo W_0: {np.mean(mc_wealth[:, 0]):.6f}")
    print(f"- Montecarlo W_T: {np.mean(mc_wealth[:, -1]):.6f}")

    print(f"\nMontecarlo Terminal value, V(t=T, w):")
    print(f"MC Mean: {mc_mean_terminal_utility:.6f}")
    print(f"MC Standard Error (paired): {mc_se_terminal_utility:.6f}")
    print(f"MC 95% CI: [{mc_confidence_interval[0]:.6f}, {mc_confidence_interval[1]:.6f}]")

    #print(np.mean(hjb_value_at_t0))
    #assert mc_confidence_interval[0] < np.mean(hjb_value_at_t0) < mc_confidence_interval[0]
 
    print(f"\nMC-HJB V(t=T,W) Confidence Interval:")
    print(f"- MC V(t=T,W): {mc_mean_terminal_utility:.6f} HJB V(t=0,W): {hjb_value_at_w0:.6f}")
    print(f"- Error: {mc_to_hjb_value_error:.6f}")
    print(f"- 95% CI: [{mc_to_hjb_value_error_ci[0]:.6f}, {mc_to_hjb_value_error_ci[1]:.6f}]")
   
    
    
if __name__ == "__main__":
    main()
