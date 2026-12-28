#!/usr/bin/env bash
# Run with: source ./activate-env.sh
if [[ ${BASH_SOURCE[0]} == "$0" ]]; then
    echo "Use 'source $0' to activate MLX in your current shell." >&2
    exit 1
fi

source "$HOME/workspace/mlx/env/bin/activate" || return 1

# Keep both packages importable when running scripts from other directories.
_kalman_root=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd) || return 1
export PYTHONPATH="$HOME/workspace/mlx:$_kalman_root${PYTHONPATH:+:$PYTHONPATH}"
unset _kalman_root
