import matplotlib.pyplot as plt
import numpy as np
from pathlib import Path
import plot

# This is the reference start wealth value at t0 from the HJB optimization
w0 = np.NAN
r = np.NAN
mu = np.NAN
sigma = np.NAN
gamma = np.NAN
T = np.NAN
hjb_theta_star_at_w0 = np.NAN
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
    hjb_theta_star_at_w0 = hjb_result["theta_star_at_w0"]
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


def run_mc_theta_star(N_m=5000, N_theta=300):
    #-----------------------------------------------------
    # Monte Carlo: Approximate optimal control, theta
    #-----------------------------------------------------
    # Antithetic sampling, original 50k and the negative complement
    z_half = np.random.standard_normal(N_m)
    z = np.concatenate([z_half, -z_half])

    # 1.5 seems to resolve closer to the analytical value
    theta_grid = np.linspace(0.0, 1.5, N_theta+1)
    utilities = np.empty_like(theta_grid)
    standard_errors = np.empty_like(theta_grid)

    # For every fixed allocation, simulate terminal wealth outcomes using
    # the same antithetic-normal shocks. This common-shock comparison makes
    # neighboring policy-grid estimates less sensitive to random noise.    
    for i, theta in enumerate(theta_grid):
        # Terminal values for a fixed allocation under geometric Brownian motion.
        terminal_wealth = w0 * np.exp(
            (r + theta * (mu - r) - 0.5 * (theta * sigma)**2) * T
            + theta * sigma * np.sqrt(T) * z
        )
        terminal_utility = crra_utility(terminal_wealth, gamma)
        # Estimate expected terminal utility and its Monte Carlo standard error.
        utilities[i] = np.mean(terminal_utility)
        standard_errors[i] = np.std(terminal_utility) / np.sqrt(z.size)


    # Select the fixed allocation with the largest empirical expected utility.
    optimal_idx = np.argmax(utilities)
    theta_star = theta_grid[optimal_idx]
    #mc_opt_utility = utilities[optimal_idx]
    opt_se = standard_errors[optimal_idx]

    print(f"\nrun_mc_theta_star:")
    print(f"- Analytical theta: {theta_analytical:.6f}")
    print(f"- HJB theta*: {hjb_theta_star_at_w0:.6f}")
    print(f"- MC theta*: {theta_star:.6f}")
    print(f"- Standard Error: {opt_se:.6f}")

    plot.plot_mc_theta_star_2d(theta_grid, utilities, theta_star, theta_analytical)

    return theta_star


def run_mc_value(N_m, N_t, theta_mc_opt):
    #-----------------------------------------------------
    # Monte Carlo: Approximate state value function, V(t,w)
    #-----------------------------------------------------
    # Calculate initial theta at w0 from the optima
    hjb_initial_theta = np.interp(w0, hjb_w_grid, hjb_theta_star[0, :])
    mc_t_grid = np.linspace(0.0, T, N_t + 1)
    dt = T / N_t
    
    z_half_paths = np.random.standard_normal((N_t, N_m // 2))
    path_shocks = np.concatenate([z_half_paths, -z_half_paths], axis=1)

    # Start at HJB theta_star and wealth at w0,
    # both taken from the HJB optimization
    mc_wealth = np.full((N_m, N_t + 1), w0)
    mc_theta = np.empty((N_m, N_t + 1))
    # Set initial control to the HJB-optimal 
    # allocation at t=0 and w=w0.
    mc_theta[:, 0] = hjb_initial_theta

    #------------------------------------------------------------------------------------------------
    # Optional benchmark to compare terminal value 
    # of the MonteCarlo simulation, does not validate hjb
    fixed_wealth = np.full((N_m, N_t + 1), w0)
    # Another optional benchmark to compare terminal
    # value of the MonteCarlo simulation, does not validate hjb
    rf_wealth = np.full((N_m, N_t + 1), w0)
    #------------------------------------------------------------------------------------------------
    
    # Each iteration advances every wealth and control path by one 
    # small time increment from the discretized time horizon
    for t in range(N_t):
        # Find time index using the last HJB policy time slice at or before this 
        # simulation time. Cap that index at the final available policy row, 
        # since the saved policy grid may not include a row at the terminal time.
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

        # Calculate two MC bencmarks for sanity check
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
    # Estimate: V(t,w) \approx U(W)
    mc_utility = crra_utility(mc_wealth, gamma)
    # Benchmarks
    fixed_utility = crra_utility(fixed_wealth, gamma)
    rf_utility = crra_utility(rf_wealth, gamma)

    print("\nrun_mc_value:")
    print(f"- MC V(t=T, W): {np.mean(mc_utility[:, -1]):.6f}")
    print(f"- Fixed-share V(t=T, W): {np.mean(fixed_utility[:, -1]):.6f}")
    print(f"- Risk-free V(t=T, W): {np.mean(rf_utility[:, -1]):.6f}")
    print(
        "- MC terminal wealth percentiles: "
        f"0%={np.percentile(mc_wealth[:, -1], 0):.6f}, "
        f"10%={np.percentile(mc_wealth[:, -1], 10):.6f}, "
        f"50%={np.percentile(mc_wealth[:, -1], 50):.6f}, "
        f"90%={np.percentile(mc_wealth[:, -1], 90):.6f}, "
        f"100%={np.percentile(mc_wealth[:, -1], 100):.6f}"
    )

    plot.plot_mc_wealth_2d(N_m, mc_t_grid, mc_wealth)
    plot.plot_mc_theta_2d(N_m, mc_t_grid, mc_theta, theta_analytical)

    return mc_utility, mc_wealth


def main():
    np.random.seed(42)

    # MC simulation parameters
    N_m = 5000  # Montecarlo paths
    N_t = 252*2  # Time steps
    N_theta = 300

    # Approximate theta*
    theta_star = run_mc_theta_star(N_m, N_theta)

    # Montecarlo to approximate of V(t,w)
    utility, wealth = run_mc_value(N_m, N_t, theta_star)

    # Compare output
    terminal_utility = utility[:, -1]
    # average terminal utility for each antithetic pair
    pair_utilities = 0.5 * (
            terminal_utility[:N_m // 2] 
            + terminal_utility[N_m // 2:]
        )
    #------------------------------------------------------------------
    # Estimate of E[U(t=T,W)] which is done by MC forward steps. 
    # The validation compares this with the HJB V(t=0,W) which is solved by
    # backward induction.
    mean_terminal_utility = np.mean(terminal_utility)
    standard_error = (
        np.std(pair_utilities, ddof=1) / np.sqrt(pair_utilities.size)
    )
    # Confidence interval at 95%
    confidence_interval = (
        mean_terminal_utility 
        + np.array([-1.96, 1.96]) * standard_error
    )
    #------------------------------------------------------------------

    # Approximate V(t=T,W) from V(t=0,W) since 
    # hjb runs backward and MC runs forward
    # V(t=T, w0)
    hjb_value_at_w0 = np.interp(w0, hjb_w_grid, hjb_value_at_t0)
    mc_to_hjb_value_error = mean_terminal_utility - hjb_value_at_w0
    mc_to_hjb_value_error_ci = confidence_interval - hjb_value_at_w0

    print("\nMonteCarlo-HJB Comparisons:") 
    print(f"- HJB value at t0, V(t=0,W): {np.mean(hjb_value_at_t0):.6f}")
    print(f"- HJB value at w0, V(t=T, w0): {hjb_value_at_w0:.6f}")
    print(f"- Analytical: {V0_analytical:.6f}")
    print(f"- Montecarlo W_0: {np.mean(wealth[:, 0]):.6f}")
    print(f"- Montecarlo W_T: {np.mean(wealth[:, -1]):.6f}")

    print(f"\nMontecarlo Terminal value, V(t=T, w):")
    print(f"- MC Mean V(t=T,w0): {mean_terminal_utility:.6f}")
    print(f"- MC Standard Error (paired): {standard_error:.6f}")
    print(f"- MC 95% CI: [{confidence_interval[0]:.6f}, {confidence_interval[1]:.6f}]")
 
    print(f"\nMC-HJB V(t=T,W) Confidence Interval:")
    print(f"- MC V(t=T,W): {mean_terminal_utility:.6f} HJB V(t=0,W): {hjb_value_at_w0:.6f}")
    print(f"- Error: {mc_to_hjb_value_error:.6f}")
    print(f"- 95% CI: [{mc_to_hjb_value_error_ci[0]:.6f}, {mc_to_hjb_value_error_ci[1]:.6f}]")
   
        
if __name__ == "__main__":
    main()
