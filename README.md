# simcoon-warp

Evaluate batches of material points with Warp on the CPU or NVIDIA GPUs. The tests compare the results with the Simcoon UMAT. This package runs independently of Fedoo and uses the released Simcoon Python library.

From this checkout, install in a virtual environment and run the point tests.

```sh
uv venv --python 3.12
uv pip install . pytest
uv run --no-sync python -m pytest -q
```

For linear isotropic elasticity, pass a six-row strain array with engineering shear and one column per point.

```python
import numpy as np
from simcoon_warp import eliso

strain = np.zeros((6, 1000), dtype=np.float64)
strain[0] = 0.001
stress = eliso(strain, 210000.0, 0.3, device="cuda:0")
```

The plasticity, Chaboche, hyperelasticity and viscoelasticity modules implement selected material models. Warp functions are separate implementations of the constitutive updates. Arbitrary C++ UMATs still need a device implementation.

For small-strain EPICP, `solid_umat(strain, increment, stress, state, work, young, poisson, yield_stress, hardening, exponent, device="cuda:0")` returns trial stress, state, work and tangent in Simcoon order. Use one column per integration point and 6, 6, 6, 8 and 4 rows on input. Hardening exponents 1 and 0.5 are supported in fixed axes at constant temperature. Retain the old arrays until the increment succeeds.

## Local checks

With the package and its test dependencies installed in the active environment, run these checks from the repository root.

```sh
uv pip install --group dev
uv run --no-sync ruff check .
uv run --no-sync ruff format --check .
uv run --no-sync ty check .
uv run --no-sync python -m pytest -q
```
