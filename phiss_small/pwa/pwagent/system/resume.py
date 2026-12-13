"""Back up generated artifacts and rewind both records to a Teacher decision boundary."""

import re
import shutil

from pwagent.system.json_writer import write_json, write_states
from pwagent.system.launch_fit import completed
from pwagent.system.utils import (
    apply_edits,
    difference,
    expand,
    model_ids,
    read_json,
    read_states,
    result_directories,
    select_file,
    state_file,
    trajectory_file,
)
from pwagent.teacher.teacher_utils import fit_records, fit_summary


def next_stage(rd, directory):
    if rd == 1:
        return "single_refine"
    return "combine_judge" if directory.name.startswith("jobs_") else "single_judge"


def audit_round(name):
    fix = re.fullmatch(r"States_phiss_fix_(best|\d+)\.audit\.json", name)
    if fix:
        return float("inf") if fix[1] == "best" else int(fix[1])
    teacher = re.fullmatch(r"(?:output|jobs)_(\d+)\.(?:audit|guide)\.json", name)
    return int(teacher[1]) + 1 if teacher else None


def checkpoint(pwa, names, start, found, cvg_thr):
    ledger = (
        read_json(select_file(pwa))
        if select_file(pwa).exists()
        else {"candidates": names, "rounds": []}
    )
    if ledger["candidates"] != names:
        raise ValueError("Catalog order differs from the saved selection")
    journal = (
        read_json(trajectory_file(pwa))
        if trajectory_file(pwa).exists()
        else {"rounds": []}
    )
    entries, rows, missing_yaml = [], [], {}
    previous = []
    for rd in range(start):
        row = dict(journal["rounds"][rd]) if rd < len(journal["rounds"]) else {}
        dirs = found.get(rd, [])
        if len(dirs) > 1:
            raise ValueError(f"Ambiguous numbered results for round {rd}: {dirs}")
        directory = dirs[0] if dirs else None
        target = state_file(pwa, rd)
        if rd < len(ledger["rounds"]):
            entry = ledger["rounds"][rd]
            if (
                entry["rd"] != rd
                or apply_edits(entry["edit"], previous, names)["model"]
                != entry["model"]
            ):
                raise ValueError(f"Inconsistent saved model at round {rd}")
            model = entry["model"]
        else:
            source = target
            if (
                not source.is_file()
                and directory
                and directory.name.startswith("jobs_")
            ):
                source = directory / "job_phiss_add/combo_0000/States.yaml"
            model = (
                model_ids(names, read_states(source))
                if source.is_file()
                else row.get("student", {}).get("model")
            )
            if not model:
                raise ValueError(f"Cannot reconstruct the model for round {rd}")
            entry = {"rd": rd, "model": model, "edit": difference(previous, model)}
        if target.is_file():
            if model_ids(names, read_states(target)) != model:
                raise ValueError(f"Saved model disagrees with {target}")
        else:
            missing_yaml[target] = expand(names, model)
        if rd:
            prior = pwa / rows[-1]["directory"]
            guide = pwa / "config/audit" / (prior.name + ".guide.json")
            if not row.get("teacher") and guide.is_file():
                row["teacher"] = read_json(guide)
            if not row.get("teacher") and prior.is_dir():
                fits = fit_records(prior, names, previous, cvg_thr)
                row["teacher"] = {
                    "summary": "Recovered fit data; historical judgment unavailable.",
                    "fits": {k: fit_summary(f) for k, f in fits.items()},
                }
        stage = next_stage(rd, pwa / rows[-1]["directory"]) if rd else "single_init"
        directory_name = directory.name if directory else row.get("directory")
        if not directory_name:
            raise ValueError(f"Missing fit directory or trajectory for round {rd}")
        if (stage == "combine_judge" and directory_name != f"jobs_{rd}") or (
            rd < 2 and directory_name != f"output_{rd}"
        ):
            raise ValueError(f"Unexpected fit directory {directory_name} in {stage}")
        row.update(rd=rd, analysis_stage=stage, directory=directory_name)
        row.setdefault("student", {**entry, "method": "recovered", "file": target.name})
        entries.append(entry)
        rows.append(row)
        previous = model
    return {"candidates": names, "rounds": entries}, {"rounds": rows}, missing_yaml


def rewind(pwa, start, found, ledger, trajectory, missing_yaml):
    config = pwa / "config"
    backup_root = pwa / f"backup_resume_{start}"
    backup_root.mkdir(exist_ok=True)
    attempt = 1
    while (backup_root / f"attempt_{attempt}").exists():
        attempt += 1
    backup = backup_root / f"attempt_{attempt}"
    (backup / "config").mkdir(parents=True)
    snapshots = (select_file(pwa), trajectory_file(pwa))
    for path in snapshots:
        if path.exists():
            shutil.copy2(path, backup / "config" / path.name)

    paths = [p for rd, dirs in found.items() if rd >= start for p in dirs]
    for path in config.glob("States_phiss_fix_*.yaml"):
        suffix = path.stem.removeprefix("States_phiss_fix_")
        if suffix == "best" or suffix.isdigit() and int(suffix) >= start:
            paths.append(path)
    audit = config / "audit"
    if audit.exists():
        paths.append(audit)
    moved, created = [], []
    try:
        for path in paths:
            dest = backup / path.relative_to(pwa)
            path.rename(dest)
            moved.append((path, dest))
        saved_audit = backup / "config/audit"
        if saved_audit.is_dir():
            audit.mkdir()
            created.append(audit)
            for src in saved_audit.iterdir():
                rd = audit_round(src.name)
                if rd is not None and rd < start:
                    dest = audit / src.name
                    created.append(dest)
                    shutil.copy2(src, dest)
        for path, states in missing_yaml.items():
            created.append(path)
            write_states(path, states)
        write_json(select_file(pwa), ledger)
        write_json(trajectory_file(pwa), trajectory)
    except BaseException:
        for path in reversed(created):
            if path.is_dir():
                path.rmdir()
            else:
                path.unlink(missing_ok=True)
        for path, dest in reversed(moved):
            dest.rename(path)
        for path in snapshots:
            saved = backup / "config" / path.name
            if saved.is_file():
                shutil.copy2(saved, path)
            else:
                path.unlink(missing_ok=True)
        raise
    print(f"Resume backup: {backup}", flush=True)


def prepare(pwa, names, args):
    found = result_directories(pwa)
    if args.auto_resume or args.resume is not None:
        start = args.resume if args.resume is not None else max(found, default=-1) + 1
        prior = found.get(start - 1, [])
        if len(prior) != 1 or not completed(prior[0]):
            raise ValueError(
                f"Round {start} requires one completed jobs_{start - 1} or output_{start - 1}"
            )
        ledger, trajectory, missing_yaml = checkpoint(
            pwa, names, start, found, args.cvg_thr
        )
        # Validate the full checkpoint before moving any files.
        if prior[0].name.startswith("jobs_"):
            fit_records(prior[0], names, ledger["rounds"][-1]["model"], args.cvg_thr)
        rewind(pwa, start, found, ledger, trajectory, missing_yaml)
        return trajectory, prior[0]
    ledger, trajectory = {"candidates": names, "rounds": []}, {"rounds": []}
    if (
        found
        or select_file(pwa).exists()
        or trajectory_file(pwa).exists()
        or (pwa / "config/audit").exists()
    ):
        rewind(pwa, 0, found, ledger, trajectory, {})
    else:
        write_json(select_file(pwa), ledger)
        write_json(trajectory_file(pwa), trajectory)
    return trajectory, None
