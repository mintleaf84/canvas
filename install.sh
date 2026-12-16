#!/bin/sh
set -eu
cd "$(dirname "$0")"

if [ "$(uname -s)" != Darwin ] || [ -n "${CI:-}" ]; then
    exec python3 -m pip install . --no-deps --force-reinstall
fi

build_root="$HOME/LocalBuilds/canvas"
mkdir -p "$build_root"
wheel_dir=$(mktemp -d "$build_root/wheels.XXXXXX")
trap 'rm -rf "$wheel_dir"' EXIT
export PYTHONPYCACHEPREFIX="${PYTHONPYCACHEPREFIX:-$build_root/cache/pycache}"
python3 setup.py egg_info --egg-base "$build_root" build --build-base "$build_root/build" \
    bdist_wheel --bdist-dir "$build_root/build/bdist" --dist-dir "$wheel_dir"
python3 -m pip install --no-deps --force-reinstall "$wheel_dir/"*.whl
