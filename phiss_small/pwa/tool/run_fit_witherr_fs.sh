#!/usr/bin/env bash
set -euo pipefail

project=/home/inituser/Workspace/pwa312
tf_pwa_root=${TF_PWA_ROOT:-$project/tf-pwa/}
python_bin=${PYTHON_BIN:-python}
channel=${CHANNEL:-phiss}
states_file=${STATES_FILE:-$project/phiss_small/pwa/config/States_phiss_fix.yaml}
output_dir=${OUTPUT_DIR:-$project/phiss_small/pwa/output/}
print_iter=${PRINT_ITER:-100}

die() { echo "run_fit_witherr_fs.sh: $*" >&2; exit 2; }

while (($#)); do
    case $1 in
        -h|--help)
            cat <<'EOF'
Usage: run_fit_witherr_fs.sh [--tf-pwa-root PATH] [--python-bin EXE]
           [--channel NAME] [--states-file YAML] [--output-dir DIR] [--print-iter N]
Command-line values override TF_PWA_ROOT, PYTHON_BIN, CHANNEL, STATES_FILE,
OUTPUT_DIR and PRINT_ITER. Use --print-iter 0 to disable iteration reports.
EOF
            exit 0 ;;
        --*=*) set -- "${1%%=*}" "${1#*=}" "${@:2}" ;;
    esac
    case $1 in
        --tf-pwa-root) tf_pwa_root=${2-} ;;
        --python-bin)  python_bin=${2-} ;;
        --channel)     channel=${2-} ;;
        --states-file) states_file=${2-} ;;
        --output-dir)  output_dir=${2-} ;;
        --print-iter)  print_iter=${2-} ;;
        *) die "unexpected argument '$1' (see --help)" ;;
    esac
    [[ -n ${2-} && $2 != --* ]] || die "$1 requires a value"
    shift 2
done

[[ -f "$states_file" ]] || die "states file not found: $states_file"
[[ -d "$tf_pwa_root/tf_pwa" ]] || die "tf-pwa source directory not found: $tf_pwa_root/tf_pwa"
[[ $print_iter =~ ^[0-9]+$ ]] || die "--print-iter must be a nonnegative integer"
case $channel in phiss|omgss|omguu) ;; *) die "unknown channel: $channel" ;; esac

script_dir=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
# A generated combo carries its own channel config and resonances.
config_dir=$script_dir
if [[ ! -f "$config_dir/config_${channel}.yaml" ]]; then
    config_dir=$script_dir/../config
fi
config_file=$config_dir/config_${channel}.yaml
[[ -f "$config_file" ]] || die "channel config not found: $config_file"
[[ -f "$config_dir/Resonances.yaml" ]] || die "resonances file not found: $config_dir/Resonances.yaml"
command -v -- "$python_bin" >/dev/null || die "Python executable not found: $python_bin"
mkdir -p -- "$output_dir" || die "cannot create output directory: $output_dir"

"$python_bin" -B -u "$script_dir/fit_witherr_fs.py" \
    --tf-pwa-root "$tf_pwa_root" --config "$config_file" \
    --states-file "$states_file" --output-dir "$output_dir" \
    --print-iter "$print_iter" 2>&1 | tee -- "$output_dir/fit.log"
