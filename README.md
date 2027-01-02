## Validating Hamilton-Jacobi-Bellman (HJB) Optimization

The HJB starts with the terminal condition $V(T,w)=U(w)$, then works backward. At each earlier time, it calculates the best expected value of the next time step. Thus, $V(0,w_0)$ represents the expected terminal utility from the initial wealth ($w_0$) using the optimal control. It is a consistency check and not a full independent proof that the control function is optimal.

Monte Carlo starts at $w_0$ works forward using the HJB policy $\theta^*(t,w)$, and averages the resulting terminal utilities. In the Monte Carlo simulation, that policy is selected from the HJB grid at each simulated time and current wealth.

1. Hamilton-Jacobi-Bellman: $V(0, w_0)$ — backward prediction
2. Monte Carlo simulation : average $U(W_T)$ — forward estimate
  
Under the same model and optimal policy, these values should agree approximately. Differences may come from Monte Carlo sampling uncertainty and numerical approximation, including discretization. The confidence interval captures sampling uncertainty only; if the HJB value falls outside it, that indicates the difference is larger than sampling uncertainty alone.

## Sample Result 
The validation estimates the HJB $V(t=T, W)$ at $−0.955406$, with a $95$% confidence interval of $[−0.955697, −0.955116]$. The mean differed from the interpolated HJB/PDE value by $−0.000949$ ($95$% CI $[−0.001239, −0.000658]$), so that gap is larger than Monte Carlo sampling uncertainty alone. The MC mean closely matches the analytical value ($−0.955400$). The interval reflects simulation sampling uncertainty, not HJB discretization error.

<table>
  <tr>
    <th style="text-align: center;">HJB - Wealth Path</th>
    <th style="text-align: center;">HJB - Optimal Policy</th>
  </tr>
  <tr>
    <td><img src="./src/figures/crra_hjb_value_3d.png" width="400" /></td>
    <td><img src="./src/figures/crra_hjb_theta_3d.png" width="400" /></td>
  </tr>
</table>

<table>
  <tr>
    <th style="text-align: center;">MonteCarlo - Wealth Path</th>
    <th style="text-align: center;">MonteCarlo - Optimal Policy</th>
  </tr>
  <tr>
    <td><img src="./src/figures/crra_mc_wealth_2d.png" width="400" /></td>
    <td><img src="./src/figures/crra_mc_theta_2d.png" width="400" /></td>
  </tr>
</table>
