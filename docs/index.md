# benchmark-systems

:::{container} home-intro

Nonlinear models. Reproducible experiments.

:::

Numerical and symbolic models for simulation and control design, with
trajectory animations for mechanical systems, electrical drives and process
systems. Simulate with SciPy, linearize with CasADi and visualize with Matplotlib.

::::{grid} 1 1 3 3
:gutter: 3
:class-container: home-cards

:::{grid-item-card} Get started
:link: quickstart
:link-type: doc

Simulate and visualize a simple pendulum.
:::

:::{grid-item-card} Explore the models
:link: models
:link-type: doc

Find state order, inputs, parameters and conventions.
:::

:::{grid-item-card} API reference
:link: api/index
:link-type: doc

Look up numerical, symbolic and animation functions.
:::

::::

## A complete experiment

Install the package with animation support.

```shell
python -m pip install "benchmark-systems[anim]"
```

Choose a model, integrate its equations and animate the result.

```python
import numpy as np
import matplotlib.pyplot as plt
from scipy.integrate import solve_ivp
from benchmark_systems.models import pendulum
from benchmark_systems.animations import Pendulum, AutoAnimation

t = np.linspace(0.0, 4.0, 201)
result = solve_ivp(
    lambda t, x: pendulum(t, x, m=1.0, L=1.0, drag=0.1),
    (0.0, 4.0), [0.8, 0.0], t_eval=t,
)

fig, ax = plt.subplots()
update = Pendulum(ax, L=1.0, theta=result.y[0])
animation, _ = AutoAnimation(fig, update, times=result.t)
plt.show()
```

The initial angle is 0.8 rad and the initial angular velocity is zero.
`drag=0.1` adds rotational damping. `result.y[0]` contains the angle
trajectory, and `result.t` supplies the animation's sample times.

```{figure} _static/pendulum.gif
:alt: Damped motion of a simple pendulum.
:width: 350px
:class: scene-preview

A complete pendulum trajectory, animated with Matplotlib.
```

## From simulation to control design

**Numerical models** are Python functions that return ODE derivatives or DAE
residuals. Use them with SciPy and solve-dae.

**Symbolic models** are CasADi factories for Jacobians, linearization and
symbolic integration. The [quadrotor LQR example](symbolic.md) develops a
controller from the model equations.

**Trajectory animations** display a completed experiment. Match the sampled
states and inputs to the scene and use the solver's time vector.

## Documentation

```{toctree}
:maxdepth: 1
:caption: Getting started

installation
quickstart
```

```{toctree}
:maxdepth: 1
:caption: Models and workflows

models
numerical
symbolic
animations
```

```{toctree}
:maxdepth: 2
:caption: Reference

api/index
changelog
```

Developed by the [SUPPRESS Research Group](https://suppress.unileon.es/en/)
at the [Universidad de León](https://www.unileon.es/).
[Source code](https://github.com/ggonzm/benchmark-systems).
