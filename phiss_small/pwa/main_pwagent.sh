#!/usr/bin/env bash
set -euo pipefail

script_dir=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
python_bin=${PYTHON_BIN:-python}
args=("$@")
for ((i=0; i<${#args[@]}; i++)); do
    case ${args[i]} in
        --python-bin) python_bin=${args[i+1]:?--python-bin requires a value} ;;
        --python-bin=*) python_bin=${args[i]#*=} ;;
    esac
done
"$python_bin" -B -u "$script_dir/pwagent/system/inference.py" "$@"
