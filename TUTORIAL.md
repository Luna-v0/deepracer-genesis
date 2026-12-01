# Tutorial

The tutorial now lives in one place, next to the rest of the manual:
**[docs/tutorial.md](docs/tutorial.md)** — rendered on the docs site as
[Tutorial](https://luna-v0.github.io/deepracer-genesis/tutorial/).

That page is the maintained copy: install, first state-vector policy, camera
policy with domain randomization, dataset collection, sweeps/HPO, renderer
choice, and run-directory layout. This file is only a pointer so the two
copies cannot drift.

## Install in one command

```bash
sh scripts/host_bootstrap.sh --python 3.12 --extras vision
. .host-venv/bin/activate
```

Local clone instead of a fresh host: `uv sync --extra vision` (see
[docs/install.md](docs/install.md) for every host and the extras table).
`torchrl` is not a dependency and must not be installed: training is
rsl-rl only.
