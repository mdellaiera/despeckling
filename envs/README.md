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
| `speckle2void.yml` | `despeckling_speckle2void` | Speckle2Void (TensorFlow 1.15, Python 3.7) |

The other method environments are not exported yet.
