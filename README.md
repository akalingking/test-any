# Pontryagin's Maximum Principle
Pontryagin's Maximum Principle (**PMP**) provides necessary conditions for determining an optimal control function $u^*(t)$ that maximizes or minimizes an objective functional subject to a system of differential equations.

The central idea is to transform a constrained optimization problem into a system of differential equations involving:

1. The state variables.
2. The adjoint (co-state) variables.
3. The Hamiltonian function.
4. The optimality condition for the control.

PMP is derived from the calculus of variations using the Lagrange multiplier method.

### The Optimal Control Problem

Consider a dynamical system:

$$
\dot{x}(t)=f\big(t, x(t),u(t)\big)
$$

$$
\begin{array}{lll}
\text{where:}&&\\
&x(t) \in\mathbb{R}^n &: \text{state vector}\\
&u(t) \in\mathbb{R}^m &: \text{control vector}\\
&f(\cdots) &: \text{system dynamics}\\
&x(0)=x_0 &: \text{initial condition}\\
\end{array}
$$

Solve the optimization problem as a minimization or maximization:

$$
J[u] = \Phi\big(x(T),T\big) + \int_0^T L\big(t, x(t),u(t) \big)\,dt
$$

$$
\begin{array}{lll}
\text{where:}&&\\
&L(t,x,u) &: \text{running reward or cost}\\
&\Phi(x(T),T) &: \text{terminal reward or cost}\\
&T &: \text{terminal time}\\
\end{array}
$$

For maximization, the optimization problem is:

$$
\max_{u}J[u]
$$
For minimization, replace the maximum by a minimum:

$$
\min_u J[u]
$$

$$
\begin{array}{lll}
\text{subject to:}&&\\
&\dot{x}=f\big(t,x(t),u(t)\big) &: \text{rate of change of state trajectory}\\
&x(t_0) = x_0 &: \text{initial condition}\\
\end{array}
$$

The challenge is that the state trajectory, $x(t)$, depends on the control function $u(t)$.

Consider an optimal control problem that moves a system's initial state from x(0)=10 to a target state x(T)=0, while minimizing the control effort. The objective is

$$
\min_u J[u] = \frac{1}{2} \int_0^T u(t)^2 dt
$$

$$
\begin{array}{lll}
\text{Subject to:}&&\\
&\dot{x}(t)=u(t)&\\
&x(0)=10&\\
&x(T)=0&\\
&T=5&
\end{array}
$$

The Hamiltonian for the minimization is defined as $H(x,u,\lambda)=\frac{1}{2}u^2 + \lambda u$, where $\lambda(t)$ is the co-state variable.The state equation is $\dot{x}=\frac{\partial H}{\partial \lambda}$, therefore $\dot{x}=u$.

Let the co-state equation as

$$
\dot{\lambda}= -\frac{\partial H}{\partial x}
$$

Since $H$ does not depend on $x$, $\dot{\lambda}=0$, therefore $\lambda$ is constant.

The optimal condition

$$
\frac{\partial H}{\partial u}=0
$$
$$
u + \lambda = 0
$$
$$
u^* = -\lambda
$$

### Charts

<div align="center">
<table>
  <tr>
    <th style="text-align: center;"></th>
  <tr>
    <td><img src="./src/figures/optimal_state_trajectory.png" width="400" /></td>
  </tr>
</table>
</div>

<div align="center">
<table>
  <tr>
    <th style="text-align: center;"></th>
  </tr>
  <tr>
    <td><img src="./src/figures/costate_trajectory.png" width="400" /></td>
  </tr>
</table>
</div>

<div align="center">
<table>
  <tr>
    <th style="text-align: center;"></th>
  </tr>
  <tr>
    <td><img src="./src/figures/optimal_control.png" width="400" /></td>
  </tr>
</table>

<div align="center">
<table>
  <tr>
    <th style="text-align: center;"></th>
  </tr>
  <tr>
    <td><img src="./src/figures/cumulative_running_cost.png" width="400" /></td>
  </tr>
</table>
</div>
