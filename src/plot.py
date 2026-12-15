import numpy as np
import matplotlib.pyplot as plt

image_path = "./figures/"
min_samples = 1000

def mc_wealth_2d(N_m, mc_t_grid, mc_wealth):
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

def mc_theta_2d(N_m, mc_t_grid, mc_theta, theta_analytical):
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

def mc_theta_star_2d(theta_grid, mc_utilities,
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


#----------------------------------------------------------------
def hjb_value_3d(t_grid, w_grid, V):
    X, Y = np.meshgrid(w_grid, t_grid[:-1])
    Z_a = V[:-1, :]
    assert np.shape(X) == np.shape(Y) == np.shape(Z_a),\
        "Meshgrid and value function shapes must match."    
    fig = plt.figure(figsize=(5,4))
    ax = fig.add_subplot(1, 1, 1, projection="3d")
    _ = ax.plot_surface(X, Y, Z_a, cmap="viridis", edgecolor="none", alpha=0.95)
    ax.set_title("CRRA Utility", fontsize=8, weight="bold", pad=10)
    ax.set_xlabel("Wealth $\\Delta w$", fontsize=7)
    ax.set_ylabel("Time $\\Delta t$", fontsize=7)
    ax.set_zlabel("$V(t,w)$", fontsize=7, labelpad=-2)
    ax.invert_xaxis()
    ax.tick_params(axis='both', which='major', labelsize=6) 
    ax.view_init(elev=30, azim=320)
    plt.tight_layout()
    plt.savefig(image_path + "crra_hjb_value_3d.png")

def hjb_theta_star_3d(t_grid, w_grid, theta_star):
    X, Y = np.meshgrid(w_grid, t_grid[:-1])
    Z_a = theta_star[:, :]
    assert np.shape(X) == np.shape(Y) == np.shape(Z_a), \
        "Meshgrid and value function shapes must match."    
    fig = plt.figure(figsize=(5,4))
    ax = fig.add_subplot(1, 1, 1, projection="3d")
    _ = ax.plot_surface(X, Y, Z_a, cmap="viridis", edgecolor="none", alpha=0.95)
    ax.set_title("CRRA Utility", fontsize=8, weight="bold", pad=10)
    ax.set_xlabel("Wealth $\\Delta w$", fontsize=7)
    ax.set_ylabel("Time $\\Delta t$", fontsize=7)
    ax.set_zlabel("$\\theta^*(t,w)$", fontsize=7, labelpad=-2)
    ax.invert_xaxis()
    ax.tick_params(axis='both', which='major', labelsize=6) 
    ax.view_init(elev=30, azim=320)
    plt.tight_layout()
    plt.savefig(image_path + "crra_hjb_theta_3d.png")


def hjb_value_2d(t_grid, N_w, V):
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


def hjb_theta_star_2d(t_grid, N_w, theta_star):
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