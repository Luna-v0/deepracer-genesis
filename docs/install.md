# Install on any host

Python **3.10–3.13** is supported (`requires-python = ">=3.10,<3.14"`); 3.12 is
the reference version. The CUDA stack is 3.13-ready, verified from PyPI
metadata and clean installs: `gs-madrona` / `gs-nyx` ship `cp312-abi3`
manylinux wheels (stable ABI → 3.13+), `quadrants`, `torch` and `tensordict`
ship native cp313 linux_x86_64 wheels, and `genesis-world` itself is a pure
wheel.

| Host | One command (from the repo root) |
|---|---|
| Local dev clone | `uv sync --extra vision` — reproduces `uv.lock`; add `--extra nyx,hpo,tracking,analysis` as needed |
| Colab / rented GPU / Podman | `sh scripts/host_bootstrap.sh --python 3.13 --extras vision,hpo,tracking,analysis` |
| Your own project (from git) | `uv add "deepracer-genesis[vision] @ git+https://github.com/Luna-v0/deepracer-genesis"` |

## The bootstrap script (rented hosts)

`scripts/host_bootstrap.sh` is POSIX shell, needs no root, and is idempotent:

- installs [uv](https://docs.astral.sh/uv/) to `~/.local/bin` if missing;
- creates **`.host-venv`** with `--python 3.12` or `3.13` (uv downloads the
  interpreter if the host lacks it) — it never touches the repo's `.venv`;
- `uv pip install -e "<repo>[extras]"` with `--extras` (default `vision`);
- exports `MPLBACKEND=Agg` and appends it to `.host-venv/bin/activate`;
- imports `deepracer_genesis` as a smoke check and prints a ready line.

Then: `. .host-venv/bin/activate` and run experiments with that python.
Re-running the script reuses the venv and the uv wheel cache.

## The MPLBACKEND trap (Colab)

Colab presets `MPLBACKEND=module://matplotlib_inline.backend_inline`. Genesis
imports matplotlib **at module load** and dies on that backend. Fix: set
`MPLBACKEND=Agg` before any genesis import. The bootstrap does this for you;
inside a notebook cell, do it yourself first:

```python
import os
os.environ["MPLBACKEND"] = "Agg"   # before importing genesis / deepracer_genesis
```

## The extras-quoting trap

`pip install -e '/path[vision]'` mis-parses the extras on some pip/shell
combinations. From the repo root use `uv pip install -e ".[vision,hpo]"`, or
quote path and extras as **one** argument:
`uv pip install -e "/path/to/deepracer-genesis[vision]"`.

## Extras (names match `pyproject.toml`)

| Extra | Pulls | For |
|---|---|---|
| `vision` | `gs-madrona>=0.0.10` | camera training (Madrona batch renderer) |
| `nyx` | `gs-nyx>=0.1.4`, `gs-nyx-plugin>=0.1.5` | Nyx path tracer |
| `tracking` | `mlflow` | experiment tracking |
| `hpo` | `optuna` | hyperparameter search |
| `analysis` | `pandas`, `matplotlib`, `gradio`, `plotly`, `kaleido>=0.2.1` | telemetry, plots, dashboards |
| `perception` | `pandas` | CNN-perception dataset reader |
| `export` | `onnx`, `onnxruntime` | ONNX export (genesis-free process) |
| `dev` | `pytest>=8`, `ruff>=0.17.0` | tests on a pip-style install |
| `docs` | `mkdocs-material`, `mkdocstrings[python]` | this site |

The uv-only `dev` **dependency-group** (jupyterlab stack, papermill, …) is the
full local environment and is synced by default together with `renderers`.

## Lockfile vs fresh resolve

`uv.lock` pins the measured stack (genesis-world 1.3.2, torch 2.12.1,
rsl-rl-lib 5.4.x); `uv sync --extra vision` reproduces it exactly. A fresh
`uv pip install -e ".[vision]"` (what the bootstrap does) resolves the newest
compatible versions instead — fine for a fresh host, but use the lock when
you need the versions a study was measured on.
