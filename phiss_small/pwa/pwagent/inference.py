#!/usr/bin/env python3
"""Run the initialization, single-fit review and add/drop review phases."""

import argparse
import re
import shutil
import subprocess
import sys
from contextlib import contextmanager
from uuid import uuid4

import yaml

from analyze_api import atomic_output, audit_answer, audit_file
from launch_fit import PWA_DIR, completed_review
from generate_fix import add_options, after_fit, configure, generate_fix, has_api_key, summarize_fits
from read_fit_product import scan_members
from state_catalog import catalog_file, expand, read_catalog, sync_catalog
from trajectory import (Trajectory, complete_scan, read_states, result_directories, scanned_baselines,
                        state_file, state_key, workflow_lock)


def infer(args, pwa=PWA_DIR):
    with workflow_lock(pwa):
        return run_workflow(args, pwa)


def restore_fit(journal, row, directory, args):
    """Adopt a numbered fit without claiming a GPT decision if its audit is missing."""
    rd, mode, pwa = row["rd"], row["mode"], journal.pwa
    scan = directory.name.startswith("jobs_")
    if (rd < 2 and scan) or (mode == "combine_judge" and not scan):
        raise ValueError(f"{directory.name} is inconsistent with {mode} in round {rd}")
    numbered = state_file(pwa, rd)
    if scan and not numbered.exists():
        snapshot = directory / "job_phiss_add" / "combo_0000" / "States.yaml"
        states = read_states(snapshot)
        with atomic_output(numbered) as stream:
            yaml.safe_dump(states, stream, allow_unicode=True, sort_keys=False)
    states = read_states(numbered)
    selection = {"states": states, "method": "recovered", "rationale": f"Recovered from {numbered.name}."}
    selection_audit = audit_file(pwa, numbered.with_suffix(".audit.json").name)
    saved = audit_answer(selection_audit, rd, "select", mode)
    if saved and state_key(saved[1]["states"]) == state_key(states):
        selection.update(rationale=saved[1]["rationale"], audit=selection_audit.relative_to(pwa).as_posix())
    elif scan and mode == "single_judge":
        ranked = audit_answer(selection_audit, rd, "rank", mode)
        if ranked:
            source = ranked[1]["source"]
            for earlier in journal.rounds:
                fit = earlier.get("fits", {}).get(source)
                if fit and state_key(fit["states"]) == state_key(states):
                    selection.update(source=source, rationale=ranked[1]["rationale"],
                                     audit=selection_audit.relative_to(pwa).as_posix())
                    break
    if rd and (previous := journal.rounds[rd - 1]).get("directory"):
        audit = audit_file(pwa, previous["directory"] + ".audit.json")
        saved = audit_answer(audit, rd, "analysis", mode)
        if saved and state_key(saved[0]["baseline_states"]) == state_key(previous["selection"]["states"]):
            row.update(analysis=saved[1], reviewed=previous["directory"], analysis_audit=audit.relative_to(pwa).as_posix(),
                       analysis_cvg_thr=saved[0]["cvg_thr"])
        if mode == "combine_judge":
            audit = audit_file(pwa, previous["directory"] + ".review.json")
            saved = audit_answer(audit, rd, "review", mode)
            if saved and state_key(saved[0]["baseline_states"]) == state_key(previous["selection"]["states"]):
                row.update(review=saved[1], review_plan=saved[0]["review_plan"],
                           review_audit=audit.relative_to(pwa).as_posix())
    row.update(selection=selection, states_file=numbered.relative_to(pwa).as_posix(), directory=directory.name,
               advance=mode == "single_judge" and scan, final=False)
    if not scan:
        row["previous_output_stamp"] = [None, None]
    return refresh_fit(journal, row, directory, args)


def refresh_fit(journal, row, directory, args):
    """Reconcile the checkpoint with the files actually present after a transfer or crash."""
    states = row["selection"]["states"]
    numbered = journal.pwa / row["states_file"]
    if row["directory"] != directory.name:
        raise ValueError(f"Trajectory and numbered configuration disagree for {directory}")
    if not numbered.exists():
        with atomic_output(numbered) as stream:
            yaml.safe_dump(states, stream, allow_unicode=True, sort_keys=False)
    if state_key(read_states(numbered)) != state_key(states):
        raise ValueError(f"{numbered} differs from the selection for {directory}")
    scan = directory.name.startswith("jobs_")
    if scan:
        # The planner may have been interrupted before writing either manifest.
        jobs = [directory / f"job_phiss_{op}" for op in ("add", "drop")]
        if not all((j / "combos.txt").is_file() or (j / "combo_0000" / "States.yaml").is_file() for j in jobs):
            return False
        try:
            members = scan_members(directory)
        except (ValueError, yaml.YAMLError):
            # A truncated planner manifest is rebuilt from the retained numbered baseline.
            return False
        fits = summarize_fits(directory, states, args.cvg_thr, members=members)
    else:
        fits = summarize_fits(directory, states, args.cvg_thr)
    if any(f["outcome"] == "incomplete" and any(f["states"].values()) for f in fits.values()):
        return False
    if scan:
        baselines = [f for f in fits.values() if f["operation"] == "baseline"]
        if len(baselines) != 2:
            return False
        if any(state_key(f["states"]) != state_key(states) for f in baselines):
            raise ValueError(f"{directory.name} baselines disagree with its numbered configuration")
        catalog = expand(read_catalog(journal.pwa)["candidates"])
        if not complete_scan(fits, states, catalog):
            return False
        if completed_review(journal.pwa, row["rd"]) is not None:
            fits.update(summarize_fits(directory, states, args.cvg_thr, scan_members(directory, ("review",))))
    row["fits"] = fits
    return True


def resume_artifacts(pwa, start, found, prior, keep_review):
    paths = [p for rd, group in found.items() if rd >= start for p in group]
    if prior and not keep_review and (prior / "job_phiss_review").is_dir():
        paths.append(prior / "job_phiss_review")
    for directory in (pwa / "config", pwa / "config" / "audit"):
        if not directory.is_dir():
            continue
        for path in sorted(directory.iterdir()):
            if not path.is_file():
                continue
            name = path.name
            fix = re.fullmatch(r"States_phiss_fix_(best|\d+)\.(?:yaml|audit\.json|response\.json)", name)
            review = re.fullmatch(r"jobs_(\d+)\.plan\.audit\.json", name)
            assessment = re.fullmatch(r"(jobs|output)_(\d+)\.(audit|review)\.json", name)
            if fix and (fix[1] == "best" or int(fix[1]) >= start):
                paths.append(path)
            elif review and (int(review[1]) >= start or (int(review[1]) == start - 1 and not keep_review)):
                paths.append(path)
            elif assessment and int(assessment[2]) >= start - 1:
                if not (keep_review and name == f"jobs_{start - 1}.audit.json"):
                    paths.append(path)
    return paths


@contextmanager
def backup_checkpoint(journal, start, paths):
    """Keep the original journal and relative paths; never replace an earlier backup."""
    pwa = journal.pwa
    root = pwa / f"backup_resume_{start}"
    backup = root
    attempt = 1
    while backup.exists():
        attempt += 1
        backup = root / f"attempt_{attempt:04d}"
    backup.mkdir(parents=True)
    snapshot = backup / journal.path.name
    if journal.path.is_file():
        shutil.copy2(journal.path, snapshot)
    catalog = catalog_file(pwa)
    catalog_backup = backup / catalog.name
    shutil.copy2(catalog, catalog_backup)
    moved = []
    try:
        for path in paths:
            target = backup / path.relative_to(pwa)
            target.parent.mkdir(exist_ok=True, parents=True)
            path.rename(target)
            moved.append((path, target))
        yield
    except BaseException:
        for path, target in reversed(moved):
            target.rename(path)
        shutil.copy2(catalog_backup, catalog)
        if snapshot.is_file():
            shutil.copy2(snapshot, journal.path)
        else:
            journal.path.unlink(missing_ok=True)
        raise
    print(f"Round {start} resume backup: {backup}", flush=True)


def resume_fits(journal, args):
    rounds = journal.rounds
    if rounds and rounds[0].get("next_mode") not in (None, "single_refine"):
        raise ValueError("The saved trajectory uses an earlier initialization. Start a fresh run.")
    found = result_directories(journal.pwa)
    available = {}
    for rd, paths in found.items():
        owned = rounds[rd].get("directory") if rd < len(rounds) else None
        choices = [p for p in paths if p.name == owned] or paths
        if choices and (args.resume is None or rd < args.resume):
            if len(choices) > 1:
                raise ValueError(f"Ambiguous fit directory for round {rd}: {choices}")
            available[rd] = choices[0]
    start = args.resume if args.resume is not None else max(available, default=-1) + 1
    if start < 0 or (start and start - 1 not in available):
        raise ValueError(f"Round {start} requires its preceding numbered output or jobs directory")
    prior = available.get(start - 1)
    checkpoint = rounds[start] if start < len(rounds) else {}
    plan = completed_review(journal.pwa, start - 1, checkpoint) if prior and prior.name.startswith("jobs_") else None
    keep_review = plan is not None
    retained = {"review_plan": {"combos": plan}} if keep_review else {}
    if keep_review and start < len(rounds):
        for key in ("analysis", "analysis_cvg_thr", "analysis_audit", "reviewed",
                    "review_plan", "review_plan_audit"):
            if key in rounds[start]:
                retained[key] = rounds[start][key]
    paths = resume_artifacts(journal.pwa, start, found, prior, keep_review)
    with backup_checkpoint(journal, start, paths):
        restore_rounds(journal, args, start, available, retained)


def restore_rounds(journal, args, start, available, retained):
    rounds = journal.rounds
    prior = available.get(start - 1)
    del rounds[start:]
    journal.data["scanned_baselines"] = list(scanned_baselines(journal.pwa).values())
    journal.data["run_id"] = str(uuid4())
    for rd in range(start):
        if rd < len(rounds):
            row = rounds[rd]
            if "next_mode" not in row:
                if rd != start - 1:
                    raise ValueError(f"Unfinished trajectory round {rd} precedes later fit directories")
                break
            if rd == start - 1 and not refresh_fit(journal, row, prior, args):
                row.pop("next_mode")
                row.pop("fits", None)
            continue
        mode = rounds[-1]["next_mode"] if rounds else "single_init"
        row = {"rd": rd, "mode": mode, "begin_rd": rounds[-1]["begin_rd"] if rd and rounds[-1]["mode"] == mode else rd}
        directory = available.get(rd)
        if directory and not restore_fit(journal, row, directory, args):
            if rd != start - 1:
                raise ValueError(f"Incomplete fit in {directory} precedes later numbered fits")
            rounds.append(row)
            break
        if not directory:
            row["history_unavailable"] = True
        scan = mode == "combine_judge" or (directory is not None and directory.name.startswith("jobs_"))
        row["next_mode"] = after_fit(mode, scan)
        rounds.append(row)
    if retained and len(rounds) == start and rounds[-1].get("next_mode") == "combine_judge":
        journal.begin(start, "combine_judge").update(retained)
    sync_catalog(journal)
    journal.save()


def run_workflow(args, pwa):
    resume = args.resume is not None or args.auto_resume
    journal = Trajectory(pwa, resume)
    configure(args, journal)
    if not resume and not (pwa / "config" / "States_phiss_fix_init.yaml").is_file() and not has_api_key(args):
        raise ValueError("Supply your provider key with --api-key or PWA_API_KEY")
    if resume:
        resume_fits(journal, args)
    rounds = journal.rounds
    if rounds and "next_mode" not in rounds[-1]:
        rd, mode = rounds[-1]["rd"], rounds[-1]["mode"]
    else:
        rd = len(rounds)
        mode = rounds[-1]["next_mode"] if rounds else "single_init"
    best = pwa / "config" / "States_phiss_fix_best.yaml"
    if mode != "done":
        best.unlink(missing_ok=True)
    while mode != "done":
        print(f"Round {rd}: {mode}", flush=True)
        mode = generate_fix(rd, mode, args, journal)
        rd += 1
    if not best.is_file():
        raise ValueError(f"Completed trajectory references a missing best configuration: {best}")
    print(f"Best configuration: {best}", flush=True)
    return best


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--auto-resume", action="store_true", help="Continue from the latest numbered output/jobs directory and pending step")
    group.add_argument("--resume", type=int, metavar="RD", help="Resume at RD from output_(RD-1) or jobs_(RD-1)")
    add_options(parser)
    infer(parser.parse_args())


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError, KeyError, RuntimeError, subprocess.CalledProcessError, yaml.YAMLError) as exc:
        sys.exit(f"inference: {exc}")
