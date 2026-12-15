#!/usr/bin/env bash
set -euo pipefail

script_dir=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
backend=${PWA_BACKEND:-tf_pwa}
python_bin=${PYTHON_BIN:-python}
tf_root=${TF_PWA_ROOT:-"$script_dir/../../tf-pwa"}
states=${STATES_FILE:-"$script_dir/config/States_phiss_fix.yaml"}
output=${OUTPUT_DIR:-"$script_dir/output"}
interval=${PRINT_ITER:-100}
channel=${CHANNEL:-phiss}
gpus=${PWA_GPUS:-}

while (($#)); do
    case $1 in
        -h|--help)
            echo "Usage: main_single.sh [--backend tf_pwa|fast] [--gpus 0,1] [--states-file YAML] [--output-dir DIR]"
            echo "       [--tf-pwa-root PATH] [--python-bin EXE] [--channel NAME] [--print-iter N]"
            exit 0 ;;
        --*=*) set -- "${1%%=*}" "${1#*=}" "${@:2}" ;;
    esac
    [[ -n ${2-} && $2 != --* ]] || { echo "$1 requires a value" >&2; exit 2; }
    case $1 in
        --backend) backend=$2 ;;
        --gpus) gpus=$2 ;;
        --python-bin) python_bin=$2 ;;
        --tf-pwa-root) tf_root=$2 ;;
        --channel) channel=$2 ;;
        --states-file) states=$2 ;;
        --output-dir) output=$2 ;;
        --print-iter) interval=$2 ;;
        *) echo "Unexpected option $1" >&2; exit 2 ;;
    esac
    shift 2
done
common=(--tf-pwa-root "$tf_root" --states-file "$states" --output-dir "$output" --print-iter "$interval")
if [[ $backend == fast && $channel == phiss ]]; then
    exec "$python_bin" -Bu "$script_dir/fast_tf_pwa/fit.py" "${common[@]}" --gpus "$gpus"
elif [[ $backend == tf_pwa ]]; then
    exec bash "$script_dir/tool/run_fit_witherr_fs.sh" "${common[@]}" --channel "$channel" --python-bin "$python_bin"
fi
echo "Unknown backend or unsupported channel: $backend/$channel" >&2
exit 2
