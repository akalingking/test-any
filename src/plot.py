import numpy as np
import matplotlib.pyplot as plt

image_path = "./figures/"
min_samples = 1000

def plot_mc_wealth_2d(N_m, mc_t_grid, mc_wealth):
    sample_count = min(min_samples, N_m)
    _, ax = plt.subplots(1, 1, figsize=(5, 4))
    ax.set_title("CRRA Monte Carlo Wealth Paths", fontsize=8, fontweight="bold")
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
    plt.savefig(image_path + "crra_mc_wealth_paths.png")

def plot_mc_theta_2d(N_m, mc_t_grid, mc_theta, theta_analytical):
    sample_count = min(min_samples, N_m)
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
    plt.savefig(image_path + "crra_mc_control_paths.png")

def plot_mc_theta_star_2d(theta_grid, mc_utilities,
                          mc_theta_star, theta_analytical):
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