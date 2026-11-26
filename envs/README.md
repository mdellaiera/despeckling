# Conda environments

Methods have conflicting dependencies (MATLAB engine, PyTorch, TensorFlow 1, JAX), so each
one runs in its own environment, named `despeckling_<method>`. After creating or
activating one, install the package without its dependencies:

```bash
$ pip install -e . --no-deps
```

| File | Environment | Used for |
|---|---|---|
| `eval.yml` | `despeckling_eval` | metrics, `pytest`, `notebooks/metrics/` |
| `tbog.yml` | `despeckling_tbog` | TBOG (JAX) |

The other method environments are not yet exported. Speckle2Void has none: it needs
TensorFlow 1.x (Python ≤ 3.7) and the packages listed in
`external/speckle2void/requirements.txt`.
