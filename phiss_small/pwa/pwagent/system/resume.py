"""Journal planned batches before launch. Resume partial fits without replaying successes."""
import re
import shutil

from pwagent.system.json_writer import write_json
from pwagent.system.launch_fit import completed, config_path, verify_plan
from pwagent.system.utils import (
    expand, read_json, read_states, result_directories, select_file, state_file, trajectory_file,
)


def save(pwa, names, rounds):
    # The trajectory is authoritative if a process exits between the two writes.
    write_json(trajectory_file(pwa), {"candidates": names, "rounds": rounds})
    keys = ("rd", "analysis_stage", "kind", "backend", "models")
    write_json(select_file(pwa), {"candidates": names,
               "rounds": [{k:r[k] for k in keys} for r in rounds]})


def verify_history(pwa, names, rounds):
    seen = set()
    for rd, row in enumerate(rounds):
        if row["rd"] != rd or (rd and not rounds[rd-1].get("teacher")):
            raise ValueError("Non-contiguous journal or missing review")
        verify_plan(row, names)
        for i, item in enumerate(row["models"], 1):
            path = config_path(pwa, rd, i)
            if path.is_file() and read_states(path) != expand(names, item["model"]):
                raise ValueError(f"State mismatch at {path}")
            if row["kind"] == "single" and row["backend"] == "fast":
                key = tuple(item["model"])
                if key in seen:
                    raise ValueError(f"Repeated model at {rd}")
                seen.add(key)
        if row["backend"] == "tf_pwa":
            prior = rounds[rd-1]
            guide = prior["teacher"]
            expected = (prior["models"][0] if row["kind"] == "scan" else guide["choice"])
            if (row["models"][0]["model"] != expected["model"]
                    or row["kind"] != prior["kind"]
                    or (row["kind"] == "scan" and (prior["backend"] != "fast"
                                                    or guide["signal"] != "pass"))):
                raise ValueError("Verification not paired with the selected model")


def backup(pwa, start, review, rounds, names):
    config = pwa/"config"
    root = pwa/f"backup_resume_{start}"
    i = 1
    while (root/f"attempt_{i}").exists():
        i += 1
    dest = root/f"attempt_{i}"
    (dest/"config").mkdir(parents=True)
    snapshots = (trajectory_file(pwa), select_file(pwa))
    for path in snapshots:
        if path.exists():
            shutil.copy2(path, dest/"config"/path.name)
    paths = [d for rd, ds in result_directories(pwa).items() if rd >= start for d in ds]
    for path in config.glob("States_phiss_fix_*.yaml"):
        m = re.fullmatch(r"States_phiss_fix_(\d+)(?:_\d+)?", path.stem)
        if path == state_file(pwa, "best") or m and int(m[1]) >= start:
            paths.append(path)
    audit = config/"audit"
    if audit.exists():
        paths.append(audit)
    moved = []
    try:
        for path in paths:
            target = dest/path.relative_to(pwa)
            path.rename(target)
            moved.append((path, target))
        old = dest/"config/audit"
        if old.exists():
            audit.mkdir()
            for path in old.iterdir():
                m = re.fullmatch(r"(student|output|jobs)_(\d+)\.(?:audit|guide)\.json", path.name)
                if m and int(m[2]) < (start if m[1] == "student" else review):
                    shutil.copy2(path, audit/path.name)
        save(pwa, names, rounds)
    except BaseException:
        for path, target in reversed(moved):
            if path == audit and audit.exists():
                for file in audit.iterdir():
                    file.unlink()
                audit.rmdir()
            target.rename(path)
        for path in snapshots:
            saved = dest/"config"/path.name
            if saved.exists():
                shutil.copy2(saved, path)
            else:
                path.unlink(missing_ok=True)
        raise
    print(f"Resume backup: {dest}")


def prepare(pwa, names, args):
    journal = trajectory_file(pwa)
    if args.resume is None and not args.auto_resume:
        if journal.exists() or select_file(pwa).exists() or result_directories(pwa) or (
                pwa/"config/audit").exists() or state_file(pwa,"best").exists():
            backup(pwa, 0, 0, [], names)
        else:
            save(pwa, names, [])
        return []
    data = read_json(journal)
    if data["candidates"] != names:
        raise ValueError("Catalog order has changed since the saved fit")
    all_rows = data["rounds"]
    start = len(all_rows) if args.auto_resume else args.resume
    if start < 0 or start > len(all_rows):
        raise ValueError(f"Resume index must be between 0 and {len(all_rows)}")
    rounds = all_rows[:start]
    verify_history(pwa, names, rounds)
    if rounds:
        last = rounds[-1]
        if not completed(pwa, last, names, args.cvg_thr) and not args.auto_resume:
            raise ValueError("Incomplete preceding fit. Use --auto-resume to finish its batch.")
        last.pop("teacher", None)
        last.pop("best", None)
    backup(pwa, start, max(start-1, 0), rounds, names)
    return rounds
