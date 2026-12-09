#!/usr/bin/env python3
"""Single-GPU fit functions for numbered configurations."""

import filecmp
import hashlib
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path
from uuid import uuid4

import yaml

from analyze_api import atomic_output, read_yaml
from read_fit_product import GROUPS, fit_outcome, plot_paths, read_trials, scan_members
from trajectory import read_states, state_file, state_key


PWA_DIR = Path(__file__).resolve().parents[1]


def add_fit_options(parser):
    parser.add_argument("--tf-pwa-root", default=os.environ.get("TF_PWA_ROOT", str(PWA_DIR.parents[1] / "tf-pwa")))
    parser.add_argument("--python-bin", default=os.environ.get("PYTHON_BIN", sys.executable))
    parser.add_argument("--print-iter", type=int, default=os.environ.get("PRINT_ITER", "100"))


def launch_fit(driver, config, states, output, args):
    if args.print_iter < 0:
        raise ValueError("--print-iter must be nonnegative")
    output.mkdir(parents=True, exist_ok=True)
    cmd = [args.python_bin, "-B", "-u", str(Path(__file__).with_name("record_projections.py")),
           str(driver.resolve()), "--tf-pwa-root", args.tf_pwa_root, "--config", str(config),
           "--states-file", str(states), "--output-dir", str(output),
           "--print-iter", str(args.print_iter)]
    with (output / "fit.log").open("wb") as log, subprocess.Popen(
            cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT) as process:
        for line in process.stdout:
            log.write(line)
            log.flush()
            print(line.decode("utf-8", errors="replace").rstrip(), flush=True)
        result = subprocess.CompletedProcess(cmd, process.wait())
    # The fit tool returns 1 for 25 failed starts. Their log is scientific evidence.
    # A killed process, a missing dependency or an unfinished Hessian is a failed job.
    if result.returncode == 1:
        outcome = fit_outcome(output)
        if outcome in ("nonconverged", "numerical_failure"):
            print(f"{output}: {outcome}, recorded for review", flush=True)
            return
    result.check_returncode()
    if fit_outcome(output) == "incomplete":
        raise RuntimeError(f"Incomplete fit products in {output}")


def run_single(rd, args, pwa=PWA_DIR):
    if rd < 0:
        raise ValueError("--rd must be nonnegative")
    states = pwa / "config" / f"States_phiss_fix_{rd}.yaml"
    launch_fit(pwa / "tool/fit_witherr_fs.py", pwa / "config/config_phiss.yaml", states, pwa / f"output_{rd}", args)


def run_combine(rd, args, pwa=PWA_DIR, resume=False):
    if rd < 0 or args.print_iter < 0:
        raise ValueError("--rd and --print-iter must be nonnegative")
    config = pwa / "config"
    jobs = pwa / f"jobs_{rd}"
    subprocess.run([
        args.python_bin, "-B", str(pwa / "tool" / "pwa_combine_states.py"),
        "--channel", "phiss", "--all-file", str(config / "States_phiss_all.yaml"),
        "--fix-file", str(config / f"States_phiss_fix_{rd}.yaml"), "--jobs-root", str(jobs),
    ], check=True)
    fit_members(jobs, scan_members(jobs), args, resume)


def fit_members(jobs, members, args, resume):
    failures = []
    for folder, member in members:
        if not any(member["states"].values()):
            (folder / "fit.log").write_text("Empty amplitude after dropping the last wave. "
                                            "No likelihood is defined.\n", encoding="utf-8")
            continue
        if resume and fit_outcome(folder) != "incomplete":
            continue
        print(f"Fitting {jobs.name}/{member['id']}", flush=True)
        try:
            launch_fit(folder / "fit_witherr_fs.py", folder / "config_phiss.yaml", folder / "States.yaml", folder, args)
        except subprocess.CalledProcessError as exc:
            if exc.returncode < 0 or exc.returncode >= 128 or exc.returncode == 2:
                raise
            failures.append(str(folder))
    if failures:
        raise RuntimeError("Unfinished scan fits: " + ", ".join(failures))


TEMPLATES = ("config_phiss.yaml", "Resonances.yaml", "fit_witherr_fs.py", "run_fit_witherr_fs.sh")


def ordered_review_edits(plan):
    """Reserve slot zero for the baseline and preserve the relative order of variants."""
    if not isinstance(plan, list):
        raise ValueError("The review plan must be a JSON array of add/drop edits")
    baseline_edit = {"add": None, "drop": None}
    empty_groups = {g: [] for g in GROUPS}
    edits = [baseline_edit]
    for edit in plan:
        if (isinstance(edit, dict) and set(edit) == {"add", "drop"}
                and all(spec is None or spec == empty_groups for spec in edit.values())):
            continue
        edits.append(edit)
    return edits


def review_combinations(plan, baseline, catalog):
    """Expand and validate the edits before assigning any directory names."""
    combos, seen = [], set()
    for i, edit in enumerate(ordered_review_edits(plan)):
        ident = f"review entry {i}"
        if not isinstance(edit, dict) or set(edit) != {"add", "drop"}:
            raise ValueError(f"{ident}: expected add and drop")
        states = {g: baseline[g].copy() for g in GROUPS}
        for op, spec in edit.items():
            if spec is None:
                continue
            if not isinstance(spec, dict) or set(spec) != set(GROUPS):
                raise ValueError(f"{ident}: invalid {op} groups")
            for g, names in spec.items():
                if not isinstance(names, list) or not all(isinstance(n, str) and n in catalog[g] for n in names):
                    raise ValueError(f"{ident}: invalid {op} catalog names in {g}")
                if len(set(names)) != len(names) or any((n in baseline[g]) != (op == "drop") for n in names):
                    raise ValueError(f"{ident}: duplicate or inapplicable {op} in {g}")
                states[g] = states[g] + names if op == "add" else [n for n in states[g] if n not in names]
        if (any(not n.endswith("p") for n in states["kstp"])
                or {n[:-1] + "m" for n in states["kstp"]} != set(states["kstm"])):
            raise ValueError(f"{ident}: the full configuration must preserve conjugate pairs")
        key = state_key(states)
        if not any(states.values()) or key in seen:
            raise ValueError(f"{ident}: empty amplitude or repeated configuration")
        seen.add(key)
        combos.append(states)
    return combos


def review_plan_file(pwa, rd):
    return pwa / "config" / f"States_phiss_review_{rd}.json"


def review_inputs(pwa, rd, plan):
    jobs = pwa / f"jobs_{rd}"
    original = jobs / "job_phiss_add" / "combo_0000"
    numbered = state_file(pwa, rd)
    baseline = read_states(original / "States.yaml")
    if numbered.is_file() and state_key(read_states(numbered)) != state_key(baseline):
        raise ValueError(f"The numbered configuration differs from the baseline fitted in {jobs}")
    expanded = review_combinations(plan, baseline, read_yaml(pwa / "config" / "States_phiss_all.yaml"))
    originals = {}
    for folder, member in scan_members(jobs):
        key = state_key(member["states"])
        if member["operation"] == "baseline":
            if key != state_key(baseline):
                raise ValueError(f"Scan baseline differs from {state_file(pwa, rd)}: {folder}")
            continue
        if key in originals:
            raise ValueError(f"Ambiguous original scan combination: {folder}")
        originals[key] = f"{member['operation']}_{folder.name}"
    combos = {"combo_0000": baseline}
    joint = 0
    for states in expanded[1:]:
        # A charged conjugate pair counts as one logical change.
        changes = sum(len(set(states[g]) ^ set(baseline[g])) for g in ("kstp", "kk"))
        if changes == 1:
            name = originals.get(state_key(states))
            if name is None:
                raise ValueError(f"No matching original single-state scan in {jobs}: {states}")
        else:
            joint += 1
            name = f"combo_{joint:04d}"
        combos[name] = states
    return jobs, combos, [original / name for name in TEMPLATES]


def finished_review_fit(folder):
    if not (folder / "fit.log").is_file():
        return False
    outcome = fit_outcome(folder)
    if outcome != "fitted":
        return outcome in ("nonconverged", "numerical_failure")
    trials, _ = read_trials(folder)
    if trials["reported"] != trials["expected"] or not trials["converged"]:
        return False
    return all((folder / name).is_file() for name in
               ("error_matrix.npy", "error_matrix.txt", "fit_frac.csv", "fit_frac_err.csv")) and bool(plot_paths(folder))


def completed_review(pwa, rd, checkpoint=None):
    """Only accept the active plan, its matching templates and terminal fit products."""
    directory = pwa / f"jobs_{rd}" / "job_phiss_review"
    if not directory.is_dir():
        return None
    try:
        saved = (checkpoint or {}).get("review_plan")
        plan = verify_review(pwa, rd, directory, saved)
        if plan is None or not checkpoint:
            return plan
        if saved and ordered_review_edits(saved["combos"]) != ordered_review_edits(plan):
            return None
        required = (saved or {}).get("individual_ids", [])
        sources = {f"jobs_{rd}/job_phiss_{mode}/{folder.name.removeprefix(mode + '_')}"
                   for mode in ("add", "drop") for folder in directory.glob(f"{mode}_combo_*") if folder.is_dir()}
        return plan if sources.issuperset(required) else None
    except (FileNotFoundError, ValueError, TypeError, KeyError, yaml.YAMLError):
        # A stopped planner or a partial transfer is not a completed review.
        return None


def scan_digest(jobs):
    digest = hashlib.sha256()
    for folder, member in scan_members(jobs):
        digest.update(member["id"].encode())
        products = ("States.yaml", "fit.log", "final_params.json", "fit_frac.csv",
                    "fit_frac_err.csv", "error_matrix.npy", "error_matrix.txt")
        for path in [*(folder / name for name in products), *plot_paths(folder)]:
            if path.is_file():
                digest.update(path.relative_to(folder).as_posix().encode())
                digest.update(hashlib.sha256(path.read_bytes()).digest())
    return digest.hexdigest()


def verify_review(pwa, rd, directory, saved):
    path = review_plan_file(pwa, rd)
    manifest = directory / "combos.txt"
    if path.is_file():
        plan = json.loads(path.read_text(encoding="utf-8"))
    elif saved:
        plan = saved["combos"]
    elif manifest.is_file():
        plan = []
        for line in manifest.read_text(encoding="utf-8").splitlines():
            if line and not line.startswith("#"):
                _, _, target, _ = line.split("\t", 3)
                plan.append(json.loads(target))
        if len(plan) < 2 or plan[0] != {"add": None, "drop": None}:
            return None
        plan = plan[1:]
    else:
        return None
    jobs, combos, templates = review_inputs(pwa, rd, plan)
    stamp = directory / "source_scan.sha256"
    if stamp.is_file() and stamp.read_text().strip() != scan_digest(jobs):
        return None
    members = scan_members(jobs, ("review",))
    if ({d.name for d in directory.iterdir() if d.is_dir()} != set(combos)
            or len(members) != len(combos) or {f.name: m["states"] for f, m in members} != combos
            or any((m["operation"] == "baseline") != (f.name == "combo_0000") for f, m in members)):
        return None
    if manifest.is_file():
        edits = dict(zip(combos, ordered_review_edits(plan), strict=True))
        if any(json.loads(member["target"]) != edits[folder.name] for folder, member in members):
            return None
    for ident, states in combos.items():
        folder = directory / ident
        if not (folder / "States.yaml").is_file() or read_states(folder / "States.yaml") != states:
            return None
        if not all((folder / f.name).is_file() and filecmp.cmp(f, folder / f.name, shallow=False)
                   for f in templates) or not finished_review_fit(folder):
            return None
    return plan


def run_review(pwa, rd, plan, args):
    jobs, combos, templates = review_inputs(pwa, rd, plan)
    directory = jobs / "job_phiss_review"
    if directory.exists():
        directory.rename(jobs / f"job_phiss_review.{uuid4().hex}.bak")
    directory.mkdir()
    rows = ["# combo_id\ttype\ttarget\tstates\n"]
    for (name, states), edit in zip(combos.items(), ordered_review_edits(plan), strict=True):
        folder = directory / name
        folder.mkdir()
        for template in templates:
            shutil.copy2(template, folder / template.name)
        with atomic_output(folder / "States.yaml") as stream:
            yaml.safe_dump(states, stream, allow_unicode=True, sort_keys=False)
        kind = "baseline" if name == "combo_0000" else "review"
        rows.append(f"{name}\t{kind}\t{json.dumps(edit)}\t{json.dumps(states)}\n")
    with atomic_output(directory / "combos.txt") as stream:
        stream.writelines(rows)
    with atomic_output(directory / "source_scan.sha256") as stream:
        stream.write(scan_digest(jobs))
    fit_members(jobs, scan_members(jobs, ("review",)), args, resume=False)
    if completed_review(pwa, rd) is None:
        raise RuntimeError(f"Incomplete targeted review fits in {jobs}")
