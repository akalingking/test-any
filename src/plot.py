import numpy as np
import matplotlib.pyplot as plt


def euler_lagrange(x_grid, y_grid, y_analytical, y_numerical, y0, y1):
    plt.figure(figsize=(5, 4))
    title="Minimal Surface Path"
    plt.plot(x_grid, y_grid, "--", color="gray", label="Straight Line")
    plt.plot(x_grid, y_analytical, "-", lw=2.5, label="Analytical")
    plt.plot(x_grid, y_numerical, "o", markersize=4, alpha=0.7, label="Numerical")
    plt.scatter([0, 1], [y0, y1], color="black", zorder=5, label="Endpoints")
    plt.tick_params(axis='both', which='major', labelsize=6) 
    plt.title(title, fontsize=8, fontweight="bold")
    plt.xlabel("$\Delta x$", fontsize=7)
    plt.ylabel("$y(x)$", fontsize=7)
    plt.legend(loc="best", fontsize=6)
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig("./figures/example_1_" + title.lower().replace("\n", "_").replace(" ", "_") + ".png")


def montecarlo(x, y_paths, y0, y1):
    # Display representative sampled curves around the numerical solution.
    plt.figure(figsize=(5, 4))
    title = "Montecarlo Simulation"
    #for y in y_paths[:50]:
    #    plt.plot(x, y, color="steelblue", alpha=0.12, linewidth=0.6)
    for y in y_paths:
        plt.plot(x, y, color="blue", linestyle=":", alpha=0.12, linewidth=0.8)
    mean_y = np.mean(y_paths, axis=0)
    plt.plot(x, mean_y, color="red", linewidth=2.0, label="Mean sampled path")
    plt.scatter([0, 1], [y0, y1], color="black", zorder=5, label="Fixed Endpoints")
    plt.title(title, fontsize=8, fontweight="bold")
    plt.xlabel("$\Delta x$", fontsize=7)
    plt.ylabel("$y(x)$", fontsize=7)
    plt.tick_params(axis="both", which="major", labelsize=6)
    plt.legend(loc="best", fontsize=6)
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig("./figures/example_1_" + title.lower().replace(" ", "_") + ".png")


def confidence_interval(diffs, mean_diff, ci_lower, ci_upper):
    # 8. Display the distribution of functional values relative to the numerical solution.
    # We use difference instead of error here to be precise
    plt.figure(figsize=(5, 4))
    title = "Montecarlo Confidence Interval"
    plt.hist(diffs, bins=30, color="steelblue", edgecolor="white")
    plt.axvspan(ci_lower, ci_upper, color="orange", alpha=0.25, label="95% CI for Mean Difference")
    plt.axvline(mean_diff, color="darkorange", linewidth=1.5, label="Mean difference")
    plt.axvline(0, color="red", linestyle="--", linewidth=1.5, label="Numerical Curve (Difference = 0)")
    plt.title(title, fontsize=8, fontweight="bold")
    plt.xlabel("Sampled J - Numerical J", fontsize=7)
    plt.ylabel("Number of Sampled Curves", fontsize=7)
    plt.tick_params(axis="both", which="major", labelsize=6)
    plt.legend(loc="best", fontsize=6)
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig("./figures/example_1_" + title.lower().replace(" ", "_") + ".png")