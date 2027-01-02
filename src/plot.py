import numpy as np
import matplotlib.pyplot as plt

fig_path = "./figures/"


def state_trajectory(t_grid, x, x_exact, x_T):
    title = "Optimal State Trajectory"
    fig, ax = plt.subplots(1, 1, figsize=(5, 4))
    ax.plot(t_grid, x, label="Numerical PMP")
    ax.plot(t_grid, x_exact, "--", label="Analytical")
    ax.axhline(x_T, color="tab:red", linestyle="--", linewidth=1, label="Target")
    ax.set_xlabel(r"$\Delta t$", fontsize=7)
    ax.set_ylabel(r"$x^*(t)$", fontsize=7)
    ax.set_title(title, fontsize=8, fontweight="bold")
    ax.tick_params(axis='both', labelcolor="black", labelsize=6)
    ax.grid(True, linestyle=":")
    ax.legend(loc="best", fontsize=6)
    fig.tight_layout()
    plt.savefig(fig_path + title.replace(" ", "_").lower()+".png", dpi=300)


def costate_trajectory(t_grid, lam, lam_exact):
    title = "CoState Trajectory"
    fig, ax = plt.subplots(1, 1, figsize=(5, 4))
    ax.plot(t_grid, lam, label="Numerical")
    ax.plot(t_grid, lam_exact, "--", label="Analytical")
    ax.set_xlabel(r"$\Delta t$", fontsize=7)
    ax.set_ylabel(r"$\lambda^*(t)$", fontsize=7)
    ax.set_title(title, fontsize=8, fontweight="bold")
    ax.tick_params(axis='both', labelcolor="black", labelsize=6)
    ax.grid(True, linestyle=":")
    ax.legend(loc="best", fontsize=6)
    fig.tight_layout()
    plt.savefig(fig_path + title.replace(" ", "_").lower()+".png", dpi=300)


def optimal_control(t_grid, u, u_exact):
    title = "Optimal Control"
    fig, ax = plt.subplots(1, 1, figsize=(5, 4))
    ax.step(t_grid, u, where="post", label="Numerical")
    ax.plot(t_grid, u_exact, "--", label="Analytical")
    ax.set_xlabel(r"$\Delta t$", fontsize=7)
    ax.set_ylabel(r"$u^*(t)$", fontsize=7)
    ax.set_title(title, fontsize=8, fontweight="bold")
    ax.tick_params(axis='both', labelcolor="black", labelsize=6)
    ax.grid(True, linestyle=":")
    ax.legend(loc="best", fontsize=6)
    fig.tight_layout()
    plt.savefig(fig_path + title.replace(" ", "_").lower()+".png", dpi=300)


def running_cost(t_grid, J):
    """ Accumulate the running cost and terminal cost on the same numerical grid."""
    title = "Cumulative Cost"
    fig, ax = plt.subplots(1, 1, figsize=(5, 4))
    ax.plot(t_grid, J, label="Cumulative cost")
    ax.set_xlabel(r"$\Delta t$", fontsize=7)
    ax.set_ylabel(r"$\mathbb{J}[u]$", fontsize=7)
    ax.set_title(title, fontsize=8, fontweight="bold")
    ax.tick_params(axis='both', labelcolor="black", labelsize=6)
    ax.grid(True, linestyle=":")
    ax.legend(loc="best", fontsize=6)
    fig.tight_layout()
    plt.savefig(fig_path + title.replace(" ", "_").lower()+".png", dpi=300)