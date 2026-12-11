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

import yaml

from analyze_api import atomic_output
from read_fit_product import fit_outcome, plot_paths, read_trials, scan_members
from state_catalog import apply_edits, expand, model_ids, read_catalog
from trajectory import read_states, state_file, state_key


PWA_DIR = Path(__file__).resolve().parents[1]


def add_fit_options(parser):
    parser.add_argument("--tf-pwa-root", default=os.environ.get("TF_PWA_ROOT", str(PWA_DIR.parents[1] / "tf-pwa")))
    parser.add_argument("--python-bin", default=os.environ.get("PYTHON_BIN", sys.executable))
    parser.add_argument("--print-iter", type=int, default=os.environ.get("PRINT_ITER", "100"))


def launch_fit(pwa, driver, config, states, output, args):
    if args.print_iter < 0:
        raise ValueError("--print-iter must be nonnegative")
    output.mkdir(parents=True, exist_ok=True)
    cmd = [args.python_bin, "-B", "-u", str(Path(__file__).with_name("record_projections.py")),
           str(pwa / "config" / "audit" / "measurements"), str(driver.resolve()), "--tf-pwa-root", args.tf_pwa_root, "--config", str(config),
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
    launch_fit(pwa, pwa / "tool/fit_witherr_fs.py", pwa / "config/config_phiss.yaml", states, pwa / f"output_{rd}", args)


def run_combine(rd, args, pwa=PWA_DIR, resume=False):
    if rd < 0 or args.print_iter < 0:
        raise ValueError("--rd and --print-iter must be nonnegative")
    ledger = read_catalog(pwa)
    names = ledger["candidates"]
    model = ledger["rounds"][str(rd)]["model"]
    baseline = expand(names, model)
    if state_key(read_states(state_file(pwa, rd))) != state_key(baseline):
        raise ValueError(f"Scan baseline and numbered YAML disagree in round {rd}")
    jobs = pwa / f"jobs_{rd}"
    # Preserve the scan tool's directory order: neutral waves, then charged pairs.
    indices = sorted(range(1, len(names) + 1), key=lambda i: names[i - 1].endswith("p/m"))
    for mode in ("add", "drop"):
        entries = [("combo_0000", "baseline", "baseline", baseline)]
        for i in indices:
            if (i in model) != (mode == "drop"):
                continue
            variant = expand(names, sorted(set(model) ^ {i}))
            entries.append((f"combo_{len(entries):04d}", mode, names[i - 1].removesuffix("p/m"), variant))
        prepare_batch(jobs / f"job_phiss_{mode}", entries, templates(pwa))
    fit_members(jobs, scan_members(jobs), args, resume)


def templates(pwa):
    return [pwa / "config" / name for name in ("config_phiss.yaml", "Resonances.yaml")] + [
        pwa / "tool" / name for name in ("fit_witherr_fs.py", "run_fit_witherr_fs.sh")]


def prepare_batch(directory, entries, inputs):
    """Write new fit inputs only. Never reuse a completed slot for a different model."""
    directory.mkdir(parents=True, exist_ok=True)
    rows = ["# combo_id\ttype\ttarget\tstates\n"]
    for name, kind, target, states in entries:
        folder = directory / name
        folder.mkdir(exist_ok=True)
        snapshot = folder / "States.yaml"
        if (folder / "fit.log").exists() or (folder / "final_params.json").exists():
            recorded = read_states(snapshot)
            if (state_key(recorded) != state_key(states)
                    or any(not filecmp.cmp(t, folder / t.name, shallow=False) for t in inputs)):
                raise ValueError(f"Existing fit has different inputs: {folder}")
        else:
            recorded = states
            for template in inputs:
                shutil.copy2(template, folder / template.name)
            with atomic_output(snapshot) as stream:
                yaml.safe_dump(states, stream, allow_unicode=True, sort_keys=False)
        rows.append(f"{name}\t{kind}\t{target}\t{json.dumps(recorded)}\n")
    with atomic_output(directory / "combos.txt") as stream:
        stream.writelines(rows)


def fit_members(jobs, members, args, resume):
    failures = []
    for folder, member in members:
        if not any(member["states"].values()):
            if (folder / "fit.log").is_file():
                continue
            (folder / "fit.log").write_text("Empty amplitude after dropping the last wave. "
                                            "No likelihood is defined.\n", encoding="utf-8")
            continue
        if resume and fit_outcome(folder) != "incomplete":
            continue
        print(f"Fitting {jobs.name}/{member['id']}", flush=True)
        try:
            launch_fit(jobs.parent, folder / "fit_witherr_fs.py", folder / "config_phiss.yaml", folder / "States.yaml", folder, args)
        except subprocess.CalledProcessError as exc:
            if exc.returncode < 0 or exc.returncode >= 128 or exc.returncode == 2:
                raise
            failures.append(str(folder))
    if failures:
        raise RuntimeError("Unfinished scan fits: " + ", ".join(failures))


def review_combinations(plan, baseline, names):
    """Verify the local ledger before using it as input to a fit."""
    previous = model_ids(names, baseline)
    if not plan or plan[0] != {"edits": [], "model": previous}:
        raise ValueError("Review slot zero must repeat the numbered baseline")
    models, seen = [], set()
    for item in plan:
        if apply_edits(item["edits"], previous, names) != item or tuple(item["model"]) in seen:
            raise ValueError("Invalid or repeated model in saved review plan")
        seen.add(tuple(item["model"]))
        models.append(expand(names, item["model"]))
    return models


def review_inputs(pwa, rd, plan):
    jobs = pwa / f"jobs_{rd}"
    original = jobs / "job_phiss_add" / "combo_0000"
    numbered = state_file(pwa, rd)
    baseline = read_states(original / "States.yaml")
    if numbered.is_file() and state_key(read_states(numbered)) != state_key(baseline):
        raise ValueError(f"The numbered configuration differs from the baseline fitted in {jobs}")
    ledger = read_catalog(pwa)
    if model_ids(ledger["candidates"], baseline) != ledger["rounds"][str(rd)]["model"]:
        raise ValueError(f"Review baseline disagrees with the catalog for round {rd}")
    expanded = review_combinations(plan, baseline, ledger["candidates"])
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
    inputs = templates(pwa)
    if any(not filecmp.cmp(t, original / t.name, shallow=False) for t in inputs):
        raise ValueError("Review fit inputs differ from the original scan templates")
    return jobs, combos, inputs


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
        plan = read_catalog(pwa)["rounds"][str(rd)].get("review")
        if not plan or (saved and saved["combos"] != plan):
            return None
        return verify_review(pwa, rd, directory, plan)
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


def verify_review(pwa, rd, directory, plan):
    manifest = directory / "combos.txt"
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
        edits = dict(zip(combos, plan, strict=True))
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


def run_review(pwa, rd, args):
    plan = read_catalog(pwa)["rounds"][str(rd)]["review"]
    jobs, combos, inputs = review_inputs(pwa, rd, plan)
    directory = jobs / "job_phiss_review"
    entries = [(name, "baseline" if name == "combo_0000" else "review", json.dumps(edit), states)
               for (name, states), edit in zip(combos.items(), plan, strict=True)]
    prepare_batch(directory, entries, inputs)
    with atomic_output(directory / "source_scan.sha256") as stream:
        stream.write(scan_digest(jobs))
    fit_members(jobs, scan_members(jobs, ("review",)), args, resume=True)
    if completed_review(pwa, rd) is None:
        raise RuntimeError(f"Incomplete targeted review fits in {jobs}")
