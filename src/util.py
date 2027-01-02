import numpy as np
import warnings

# Run a Courant-Friedrichs-Lewy (CFL) diagnostic by estimating 
# bounds for the corresponding explicit upwind/central advection-diffusion
# stencil. Note that this is a grid-based diagnostic only, optimization 
# uses analytic CRRA derivatives, not that spatial stencil.
def run_cfl_diagnostic(
    w_grid:np.ndarray,
    dw: float,
    dt: float,
    gamma:float,
    mu: float,
    sigma: float,
    r: float
) -> bool:                                                                                                      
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