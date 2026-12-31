# simcoon-warp

Use Warp for batches of material points in a Simcoon program. Choose the provider at the call site. Importing the plugin leaves `simcoon.umat` and the Python UMAT registry unchanged. You can install it without Fedoo.

```sh
uv venv --python 3.12
uv pip install "simcoon==2.7.1" "simcoon-warp @ git+https://github.com/kmarchais/simcoon-warp.git@main"
```

## Material examples

[Example videos and source](https://kmarchais.github.io/simcoon-warp/) · [Export the measured curves](examples/measurements.py)

Build the illustrated guide with `uvx zensical@0.1.8 build --strict`. Open `site/index.html` to play the videos beside the code.

Run these FP64 examples from the simcoon-warp checkout. The first runs on a CPU. Omit `--device cpu` for CUDA.

```sh
uv run --no-project python -m examples.elastic_shear --device cpu
```

| Example | What to check |
| --- | --- |
| [Elastic shear](examples/elastic_shear.py) | Hooke’s law at 4,097 points. Peak shear stress is 161.538 MPa. |
| [Cyclic J2](examples/cyclic_j2.py) | Compare stress, state, work and tangent with Simcoon at each of four steps. |
| [Chaboche tangent](examples/chaboche_tangent.py) | Compare six tangent columns against finite differences as the loading direction changes. |
| [Calibration](examples/calibration.py) | Recover a synthetic yield stress of 200 MPa for J2 and Chaboche. |

For the other three examples, use CUDA. Only calibration needs SciPy.

```sh
uv run --no-project python -m examples.cyclic_j2
uv run --no-project python -m examples.chaboche_tangent
uv pip install scipy
uv run --no-project python -m examples.calibration
```

For a complete finite element model, [run these materials in Fedoo](#using-fedoo).

## Switch one batch to Warp

This example runs a 3D EPICP plasticity increment with the original Simcoon UMAT and the Warp extension. Pass one column per integration point and use engineering shear. Both calls return stress, state, work and the algorithmic tangent.

```python
import numpy as np
import simcoon as sim
import simcoon_warp as sw

n = 4096
strain = np.zeros((6, n), order="F")
increment = np.zeros_like(strain)
increment[0] = 0.003
stress = np.zeros_like(strain)
state = np.zeros((8, n), order="F")
work = np.zeros((4, n), order="F")
rotation = np.broadcast_to(np.eye(3)[:, :, None], (3, 3, n))
props = np.array([210000.0, 0.3, 0.0, 250.0, 1000.0, 1.0])[:, None]

args = (
    "EPICP",
    strain,
    increment,
    np.empty(0),
    np.empty(0),
    stress,
    rotation,
    props,
    state,
    0.0,
    1.0,
    work,
)
reference = sim.umat(*args, start=True)
trial = sw.umat(*args, start=True, device="cuda:0")

for actual, expected in zip(trial, reference, strict=True):
    np.testing.assert_allclose(actual, expected, rtol=1e-8, atol=1e-8)
```

Keep the old arrays until the step succeeds. On acceptance, advance the total strain, take the first three outputs as the next stress, state and work, and use `start=False` for subsequent increments. To retry, keep the old history and change the increment. Use `device="cpu"` to run the Warp kernel on the CPU.

### Supported calls

- `sw.umat` accepts Simcoon's arguments through `temp` in the same order. Pass later options by keyword. Use homogeneous small-strain properties in 3D with fixed axes, zero temperature and thermal expansion, and `tangent_mode=2`.
- Pass empty deformation gradients and identity rotations. Broadcasting one identity as above saves memory and avoids scanning a separate matrix per point. A full rotation array is checked at every point.
- Initialize with zero stress, state and work. With `start=None`, Simcoon 2.7 infers initialization at times up to 1e-9. Set `start=False` explicitly when continuing from a nonzero history at time zero.
- Unsupported calls raise by default. With `fallback="simcoon"`, the plugin warns and forwards the call to Simcoon, including any in-place updates that Simcoon normally makes. Warp execution failures propagate.
- The square-root hardening tangent can differ from Simcoon 2.7.1 near first yield. Warp evaluates the slope at the updated plastic strain.

| UMAT | State rows | Parameters |
| --- | ---: | --- |
| `ELISO` | 1 | Young’s modulus, Poisson ratio, zero expansion |
| `EPICP` | 8 | Elastic values, yield stress, hardening modulus and exponent 1 or 0.5 |
| `EPCHA` | 33 | Elastic values, yield stress, Voce Q and b, then two (C, D) pairs |
| `ZENER_closed` | 8 | Elastic values and one viscous branch |
| `PRONK_closed` | 7 + 7 per branch | Elastic values, branch count and one parameter set per branch |

Each viscoelastic branch takes Young’s modulus, Poisson ratio, bulk viscosity and shear viscosity. Use a positive time step for viscoelastic loading. At zero strain and zero history, a zero time step returns the instantaneous elastic tangent for initialization.

## Select an installed batch provider

The [Simcoon integration branch](https://github.com/kmarchais/simcoon/tree/feat/warp-tryout) combines [batch discovery](https://github.com/3MAH/simcoon/pull/186) and [loading path backends](https://github.com/3MAH/simcoon/pull/187). For a source build, follow the [build instructions](https://github.com/kmarchais/simcoon/blob/feat/warp-tryout/docs/installation.rst#building-from-source) using `git clone --branch feat/warp-tryout https://github.com/kmarchais/simcoon.git` in place of the upstream clone. Install this plugin in the same environment. Resolve the evaluator once before the load loop.

```python
import simcoon as sim

umat = sim.get_umat("wp_umat")
```

In the example above, omit `import simcoon_warp as sw` and use
`trial = umat(*args, start=True, device="cuda:0")`. The first argument
still names the material, here `"EPICP"`. Selecting the provider leaves
`sim.umat` and the registered `PYEXT` law unchanged.

Simcoon looks up `wp_umat` in the `simcoon.umat_backends` entry point group.
The lookup loads the adapter. Warp loads on the first supported batch.
Stock Simcoon 2.7.1 still uses the explicit `sw.umat` call above.

## Solve a prescribed elastic path

With the experimental Simcoon solver hook, `wp_eliso` evaluates all prescribed
strains in a single Warp launch. It supports linear loading steps, unloading
and repeated cycles at constant temperature with the default solver controls.
Every strain component must be prescribed. Stress control and material models
with history need a different solver.

Check the signature first. **Simcoon 2.7.1 silently ignores the backend
keyword and runs the native solver.**

```python
from inspect import signature
from simcoon import solver

if "backend" not in signature(solver.solve).parameters:
    raise RuntimeError("Simcoon requires the solver backend hook")

step = solver.StepMeca("strain", value=[0.002, 0, 0, 0, 0, 0.001], ninc=1024)
result = solver.solve(step, "ELISO", [210000.0, 0.3, 0.0], 1, backend="wp_eliso")
```

`wp_eliso` uses the independent `simcoon.solver_backends` entry point group.
The existing batch provider `wp_umat` still takes one increment across many
material points.

## Other entry points

`sw.solid_umat` accepts the five EPICP field arrays and five scalar material parameters directly. For isotropic elasticity with zero initial stress, `sw.eliso(strain, young, poisson)` returns stress only. `sw.eliso_device` accepts and returns Warp arrays.

The Chaboche, neo-Hookean and viscoelastic kernels remain available to device solvers. Existing named imports still work. These kernels have their own state and tangent conventions. The batch adapter does not dispatch arbitrary C++ UMATs.

## Check the Chaboche tangent

[Compare the EPCHA tangents](examples/chaboche_tangent.py) against centered differences of Simcoon's stress update. Each step perturbs all six strain components at fixed history. Only the unperturbed result advances the load path.

```sh
uv run --no-project python -m examples.chaboche_tangent
```

Simcoon 2.7.1 [documents the state coupling omitted by its cutting-plane tangent](https://github.com/3MAH/simcoon/blob/43dc4bdfdf41f4b94e0dff1c908ffa716686fc48/include/simcoon/Continuum_mechanics/Umat/tangent_assembly.hpp#L155-L163). With kinematic hardening, the backstress changes as the flow direction changes. The stress and history can agree even when the tangents differ.

For `EPCHA`, `sw.umat` calls `sw.epcha_trial` to differentiate the discrete return map. Simcoon 2.7.1 approximates that derivative. The full Warp tangent can be nonsymmetric after a change of loading direction. The resident Fedoo solver uses the symmetric part for conjugate gradients. Use `EPCHA` for the default cutting-plane update. The adapter does not implement `EPCHA_closed`.

### Optional Chaboche substeps

Pass `max_equivalent_increment=0.004` to `sw.epcha_trial` or `sw.umat` for small-strain `EPCHA`. The default takes one material update. With a limit, each point follows a straight strain path in pieces of equivalent deviatoric strain up to that length. The final piece takes the remainder. More than 128 pieces raises an error.

The batch accumulates work and differentiates the whole path, including the moving substep boundaries. The limit controls strain, not stress error. Check global step refinement separately when the loading direction changes.

## Using Fedoo

The [Fedoo plate and cube examples](https://github.com/kmarchais/fedoo-warp/blob/main/examples/simcoon_j2.py) combine `umat=sw.umat` with `increment_solver="wp_newton"`. Follow the [fedoo-warp installation instructions](https://github.com/kmarchais/fedoo-warp#nonlinear-static-problems) for the required Fedoo branch. Released Simcoon works unchanged.

With the batch alone, each call returns arrays to Fedoo on the CPU. With the resident solver, Fedoo initializes the material through the batch, then the solver updates the material history on the GPU.

For local substeps, replace `umat=sw.umat` with `umat=sw.SubsteppedChaboche(max_equivalent_increment=0.004)` in a 3D `EPCHA` model. Use matching plugin revisions. Fedoo still controls the global increments.

## Local checks

```sh
uv pip install --group dev
uv run --no-sync ruff check .
uv run --no-sync ruff format --check .
uv run --no-sync ty check .
uv run --no-sync python -m pytest -q
```

## Differentiable material calibration

Run from the checkout with Python 3.12 and a CUDA device.

```sh
uv venv --python 3.12
uv pip install . scipy
uv run --no-project python -m examples.calibration
```

[Calibration](examples/calibration.py) fits one yield stress from seven strain
states with load reversals. The 3D EPICP and EPCHA kernels supply synthetic
stress differences and independent centered finite differences. Warp records
a reduced return map on the path ε = diag(e, −e/2, −e/2), keeping a separate
state for each step. The example checks the loss gradient at 160 MPa and
recovers 200 MPa for both laws.

The reduced equations assume a fixed deviatoric axis. Changing the path or
properties requires checking the return iterations again. At a yield switch
the derivative can be discontinuous.
