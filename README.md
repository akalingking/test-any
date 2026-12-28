# Sandbox - [Test anything here]

## Euler-Lagrange Equation

The **Euler–Lagrange** equation is a second-order differential equation that finds the function where a given integral is stationary with small perturbations around the function that do not change the total value to first order. Since that differentiable function is stationary at the local extrema, it is useful for finding the maximum or minimum of a functional in optimization problems.

Given the length $s$ of a curve where $x\in[a,b]$, find a real-valued function $y(x)$ that lies on a plane with the same interval $[a,b]$ such that $y(a)=c$ and $y(b)=d$ for which the path length along the curve is traced by $y$ is as small as possible.

$$
\begin{align*}
s = \sqrt{dx^2 + dy^2}
\end{align*}
$$

<div align="center">
<table>
  <tr>
    <th style="text-align: center;">Numerical Solution</th>
  <tr>
    <td><img src="./src/figures/example_1_minimal_surface_path.png" width="400" /></td>
  </tr>
</table>
</div>

<div align="center">
<table>
  <tr>
    <th style="text-align: center;">Montecarlo Simulation</th>
  </tr>
  <tr>
    <td><img src="./src/figures/example_1_montecarlo_simulation.png" width="400" /></td>
  </tr>
</table>
</div>

<div align="center">
<table>
  <tr>
    <th style="text-align: center;">Confidence Interval</th>
  </tr>
  <tr>
    <td><img src="./src/figures/example_1_montecarlo_confidence_interval.png" width="400" /></td>
  </tr>
</table>
</div>
