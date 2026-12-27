#!/usr/bin/env bash
set -euo pipefail

project=/home/inituser/Workspace/pwa312
tf_pwa_root=${TF_PWA_ROOT:-$project/tf-pwa/}
python_bin=${PYTHON_BIN:-python}
channel=${CHANNEL:-phiss}
all_file=${ALL_FILE:-$project/phiss_small/pwa/config/States_phiss_all.yaml}
fix_file=${FIX_FILE:-$project/phiss_small/pwa/config/States_phiss_fix.yaml}
jobs_root=${JOBS_ROOT:-$project/phiss_small/pwa/jobs/}
print_iter=${PRINT_ITER:-100}

backend=${PWA_BACKEND:-tf_pwa}
gpus=${PWA_GPUS:-}
die() { echo "main_combine.sh: $*" >&2; exit 2; }

while (($#)); do
    case $1 in
        -h|--help)
            cat <<'EOF'
Usage: main_combine.sh [--backend tf_pwa|fast] [--gpus 0,1] [--tf-pwa-root PATH] [--python-bin EXE] [--channel NAME]
           [--all-file YAML] [--fix-file YAML] [--jobs-root DIR] [--print-iter N]
Command-line values override TF_PWA_ROOT, PYTHON_BIN, CHANNEL, ALL_FILE,
FIX_FILE, JOBS_ROOT and PRINT_ITER. Each scan includes the baseline as combo_0000.
EOF
            exit 0 ;;
        --*=*) set -- "${1%%=*}" "${1#*=}" "${@:2}" ;;
    esac
    case $1 in
        --backend)     backend=${2-} ;;
        --gpus)        gpus=${2-} ;;
        --tf-pwa-root) tf_pwa_root=${2-} ;;
        --python-bin)  python_bin=${2-} ;;
        --channel)     channel=${2-} ;;
        --all-file)    all_file=${2-} ;;
        --fix-file)    fix_file=${2-} ;;
        --jobs-root)   jobs_root=${2-} ;;
        --print-iter)  print_iter=${2-} ;;
        *) die "unexpected argument '$1' (see --help)" ;;
    esac
    [[ -n ${2-} && $2 != --* ]] || die "$1 requires a value"
    shift 2
done

[[ $backend == tf_pwa || ( $backend == fast && $channel == phiss ) ]] || die "unsupported backend/channel"
[[ -f "$all_file" ]] || die "candidate states file not found: $all_file"
[[ -f "$fix_file" ]] || die "baseline states file not found: $fix_file"
[[ -d "$tf_pwa_root/tf_pwa" ]] || die "tf-pwa source directory not found: $tf_pwa_root/tf_pwa"
[[ $print_iter =~ ^[0-9]+$ ]] || die "--print-iter must be a nonnegative integer"

script_dir=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
"$python_bin" -B "$script_dir/tool/pwa_combine_states.py" \
    --channel "$channel" --all-file "$all_file" --fix-file "$fix_file" --jobs-root "$jobs_root"

# Both manifests are complete before the first process takes the GPU.
if [[ $backend == fast ]]; then
    status=0
    "$python_bin" -Bu "$script_dir/fast_tf_pwa/fit.py" --tf-pwa-root "$tf_pwa_root" \
        --all-file "$all_file" --jobs-root "$jobs_root" --print-iter "$print_iter" --gpus "$gpus" || status=$?
    ((status < 128)) || exit "$status"
else
    status=0
    failed=()
    for mode in add drop; do
        job_dir=$jobs_root/job_${channel}_$mode
        while IFS=$'\t' read -r combo_id kind target states; do
            [[ $combo_id == '#'* ]] && continue
            combo_dir=$job_dir/$combo_id
            if [[ $kind == drop ]]; then
                if "$python_bin" -B -c 'import json,sys; sys.exit(int(any(json.loads(sys.argv[1]).values())))' "$states"; then
                    continue
                fi
            fi
            echo "Fitting $combo_dir"
            bash "$combo_dir/run_fit_witherr_fs.sh" \
                --tf-pwa-root "$tf_pwa_root" --python-bin "$python_bin" --channel "$channel" \
                --states-file "$combo_dir/States.yaml" --output-dir "$combo_dir" \
                --print-iter "$print_iter" </dev/null || {
                status=$?
                (( status < 128 )) || exit "$status"
                failed+=("$combo_dir")
            }
        done < "$job_dir/combos.txt"
    done

    if (( ${#failed[@]} )); then
        printf 'Fit failed in %s\n' "${failed[@]}" >&2
        status=1
    fi
fi

"$python_bin" -Bu "$script_dir/pwagent/system/significance.py" \
    --jobs-root "$jobs_root" --channel "$channel" --backend "$backend" --tf-pwa-root "$tf_pwa_root"
exit "$status"
