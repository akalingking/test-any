## Validating Hamilton-Jacobi-Bellman (HJB) Optimization

The HJB starts with the terminal condition $V(T,w)=U(w)$, then works backward. At each earlier time, it calculates the best expected value of the next time step. Thus, $V(0,w_0)$ represents the expected terminal utility from starting at wealth ($w_0$) and following the optimal policy.

Monte Carlo starts at $w_0$ works forward using the HJB policy $\theta^*(t,w)$, and averages the resulting terminal utilities. In the Monte Carlo simulation, that policy is selected from the HJB grid at each simulated time and current wealth.

1. Hamilton-Jacobi-Bellman: $V(0, w_0)$ — backward prediction
2. Monte Carlo simulation : average $U(W_T)$ — forward estimate
  
They should agree approximately, and minor difference will reflect sampling noise and numerical discretization. The confidence interval accounts for Monte Carlo sampling uncertainty; if the HJB value lies within it, that is consistent with agreement.

This checks whether the forward simulation under the computed HJB policy matches the HJB’s backward value prediction. It is a consistency check and not a fully independent proof that the policy is optimal.

## Sample Results
The validation estimates the HJB $V(t=T, W)$ at $−0.955406$, with a $95$% confidence interval of $[−0.955697, −0.955116]$. The mean differed from the interpolated HJB/PDE value by $−0.000949$ ($95$% CI $[−0.001239, −0.000658]$), so that gap is larger than Monte Carlo sampling uncertainty alone. The MC mean closely matches the analytical value ($−0.955400$). The interval reflects simulation sampling uncertainty, not HJB discretization error.

<table>
  <tr>
    <th style="text-align: center;">HJB - Wealth Path</th>
    <th style="text-align: center;">HJB - Optimal Policy</th>
  </tr>
  <tr>
    <td><img src="./figures/crra_hjb_value_3d.png" width="400" /></td>
    <td><img src="./figures/crra_hjb_theta_3d.png" width="400" /></td>
  </tr>
</table>

<table>
  <tr>
    <th style="text-align: center;">MonteCarlo - Wealth Path</th>
    <th style="text-align: center;">MonteCarlo - Optimal Policy</th>
  </tr>
  <tr>
    <td><img src="./figures/crra_mc_wealth_paths_montecarlo.png" width="400" /></td>
    <td><img src="./figures/crra_mc_control_paths_montecarlo.png" width="400" /></td>
  </tr>
</table>
