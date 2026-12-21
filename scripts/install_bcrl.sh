#!/usr/bin/env bash
# Separate training Python; leave the Python 3.8 MetaDrive environment intact.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."

src=output/upstream-bcrl
revision=c4de5223bf6c2b237c47419bb736163019fc9f12
env_dir=output/bcrl-env
python_bin="${BCRL_PYTHON:-python3.11}"
patch=../../patches/bcrl-offline672.patch

if [[ ! -e "$src" ]]; then
    git clone --no-checkout https://github.com/janakact/bcrl.git "$src"
    git -C "$src" switch --detach "$revision"
fi
if [[ "$(git -C "$src" rev-parse HEAD)" != "$revision" ]]; then
    echo "Expected BCRL $revision in $src; refusing to change an existing checkout." >&2
    exit 1
fi
if ! git -C "$src" apply --reverse --check "$patch" 2>/dev/null; then
    git -C "$src" apply "$patch"
fi

if [[ ! -e "$env_dir" ]]; then
    if command -v "$python_bin" >/dev/null; then
        "$python_bin" -m venv "$env_dir"
    else
        conda create -y --prefix "$env_dir" python=3.11 pip
    fi
fi
py="$env_dir/bin/python"
"$py" -c 'import sys; assert sys.version_info[:2] == (3, 11), "BCRL requires Python 3.11"'
"$py" -m pip install -r requirements-bcrl.txt
"$py" -m pip check
"$py" -c 'from pathlib import Path; from baseline672.bcrl_train import upstream; upstream(Path("output/upstream-bcrl"))'
echo "BCRL ready. Train with $py and drive with your original MetaDrive environment."
