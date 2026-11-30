#!/bin/sh
# Bootstrap deepracer-genesis on a fresh/rented host (Colab, RunPod, Podman).
# Creates .host-venv (NEVER the repo's .venv), installs the package editable
# with the requested extras, and sets MPLBACKEND=Agg (Colab's inline backend
# kills genesis's module-load matplotlib import). Idempotent: an existing
# .host-venv on the right Python is reused; uv caches the wheels.
#
# Usage: sh scripts/host_bootstrap.sh [--python 3.12|3.13] [--extras vision,hpo,tracking,analysis]
set -eu

PY=3.12
EXTRAS=vision
while [ $# -gt 0 ]; do
    case "$1" in
        --python) PY=$2; shift 2 ;;
        --extras) EXTRAS=$2; shift 2 ;;
        *) echo "host_bootstrap: unknown arg: $1" >&2; exit 2 ;;
    esac
done
case "$PY" in 3.12|3.13) ;; *) echo "host_bootstrap: --python must be 3.12 or 3.13" >&2; exit 2 ;; esac

ROOT=$(CDPATH= cd -- "$(dirname -- "$0")/.." && pwd)
VENV="$ROOT/.host-venv"

# Install uv if missing (user-local, no root needed).
if ! command -v uv >/dev/null 2>&1; then
    curl -LsSf https://astral.sh/uv/install.sh | sh
    PATH="$HOME/.local/bin:$PATH"
fi

# Genesis imports matplotlib at module load; force the headless backend.
export MPLBACKEND=Agg

# Create the venv only if absent or on the wrong Python.
if [ ! -x "$VENV/bin/python" ] || \
   [ "$("$VENV/bin/python" -c 'import sys; print("%d.%d" % sys.version_info[:2])')" != "$PY" ]; then
    uv venv --python "$PY" "$VENV"
fi

# Editable install. Explicit --python so a stray VIRTUAL_ENV cannot redirect
# it; path+extras quoted as ONE argument (the `'/path[vision]'` mis-parse).
if [ -n "$EXTRAS" ]; then SPEC="$ROOT[$EXTRAS]"; else SPEC="$ROOT"; fi
uv pip install --python "$VENV/bin/python" -e "$SPEC"

# Make `source .host-venv/bin/activate` set Agg as well (guarded append).
if ! grep -q MPLBACKEND "$VENV/bin/activate"; then
    printf '\n# genesis imports matplotlib at load; keep it off the inline backend\nexport MPLBACKEND=Agg\n' >> "$VENV/bin/activate"
fi

# Prove the install, then report ready.
"$VENV/bin/python" -c 'import deepracer_genesis; print("deepracer-genesis", deepracer_genesis.__version__)'
echo "host ready: . $VENV/bin/activate   (python $PY, extras [$EXTRAS], MPLBACKEND=Agg)"
