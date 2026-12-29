# Euler-Lagrange Equation

The **Euler–Lagrange** equation is a second-order differential equation that finds the function where a given integral is stationary with small perturbations around the function that do not change the total value to first order. Since that differentiable function is stationary at the local extrema, it is useful for finding the maximum or minimum of a functional in optimization problems.

Given a real-valued function $y(x)$ on $[a,b]$, with $a<b$, fixed endpoint values $y(a)=c$ and $y(b)=d$, and $y(x)>0$ throughout the interval, find the curve that minimizes the area obtained by revolving it about the $x$-axis.

The area element is

$$
\begin{align*}
dA &= 2\pi y(x)\sqrt{dx^2+dy^2} \\
&= 2\pi y(x)\sqrt{1+y'(x)^2}\,dx.
\end{align*}
$$

The constant $2\pi$ does not affect the minimizer, so the variational problem is

$$
J[y]=\int_a^b y(x)\sqrt{1+y'(x)^2}\,dx,
\qquad
L(x,y,y')=y\sqrt{1+y'^2}.
$$

For this Lagrangian, the Euler–Lagrange equation has the catenary solution

$$
\boxed{y(x)=C\cosh\left(\frac{x-A}{C}\right)},
$$

where $C$ and $A$ are determined by the endpoint conditions

$$
C\cosh\left(\frac{a-A}{C}\right)=c,
\qquad
C\cosh\left(\frac{b-A}{C}\right)=d.
$$

The implementation in [`src/example.py`](./src/example.py) uses midpoint values and finite differences to approximate this functional numerically, and `fsolve` to determine $C$ and $A$ from the endpoint conditions. The straight line in the plot is a comparison baseline, not the analytical minimizer for this surface-area problem.

<div align="center">
<table>
  <tr>
    <th style="text-align: center;">Euler-Lagrange</th>
  <tr>
    <td><img src="./src/figures/example_euler_lagrange.png" width="400" /></td>
  </tr>
</table>
</div>

<div align="center">
<table>
  <tr>
    <th style="text-align: center;">Montecarlo</th>
  </tr>
  <tr>
    <td><img src="./src/figures/example_montecarlo.png" width="400" /></td>
  </tr>
</table>
</div>

<div align="center">
<table>
  <tr>
    <th style="text-align: center;">Comparison</th>
  </tr>
  <tr>
    <td><img src="./src/figures/example_confidence_interval.png" width="400" /></td>
  </tr>
</table>
</div>
