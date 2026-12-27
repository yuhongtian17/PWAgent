"""Journal planned batches before launch. Resume partial fits without replaying successes."""
import re
import shutil

from pwagent.system.memory import update_board
from pwagent.system.queueing import materialize, pool, remaining
from pwagent.system.json_writer import write_json
from pwagent.system.history import History, is_proposal
from pwagent.system.launch_fit import completed, config_path, verify_plan
from pwagent.system.utils import (
    expand, read_json, read_states, result_directories, select_file, state_file, trajectory_file,
)


def criteria(args):
    return {k: getattr(args, k) for k in ("uncvg_thr", "sigma_drop_thr", "sigma_add_thr",
            "unctn_drop_thr", "unctn_add_thr", "verify_scan", "single_judge_max_rd",
            "combine_judge_max_rd")}


def save(pwa, names, rounds):
    # The trajectory is authoritative if a process exits between the two writes.
    write_json(trajectory_file(pwa), {"version": 5, "candidates": names, "rounds": rounds})
    update_board(pwa, rounds)
    keys = ("rd", "analysis_stage", "kind", "backend", "models")
    write_json(select_file(pwa), {"version": 5, "candidates": names, **History(rounds).index(),
               "rounds": [{k:r[k] for k in keys} for r in rounds]})


def verify_queue(prior, row):
    history = History(prior)
    eligible = pool(history)
    maximum = prior[0]["criteria"]["combine_judge_max_rd"]
    expected = min(remaining(prior, maximum), len(eligible))
    choice = row["selection"]
    ranking = choice.get("priority", [])
    if (prior[-1]["teacher"]["signal"] != "choose_baseline" or not expected
            or not isinstance(ranking, list) or len(ranking) != expected):
        raise ValueError("Baseline priority length or stage mismatch")
    seen = set()
    passes = sum(f["single_check"] == "pass" for f in eligible.values())
    for n, item in enumerate(ranking):
        source = item.get("source") if isinstance(item, dict) else None
        if (not isinstance(source,str) or source not in eligible or source in seen
                or (eligible[source]["single_check"] == "pass") != (n < passes)
                or not isinstance(item.get("reason"),str) or not item["reason"].strip()):
            raise ValueError("Invalid Student priority entry")
        seen.add(source)
    replay = materialize(history, eligible, ranking)
    if (row["models"][0]["model"] != replay["models"][0]["model"]
            or any(choice.get(k) != v for k,v in replay.items() if k != "models")):
        raise ValueError("Baseline choice, changes or remaining priority differ from journal")


def verify_history(pwa, names, rounds):
    counts, scanned = {}, set()
    for rd, row in enumerate(rounds):
        seen = set()
        if row["rd"] != rd or (rd and not rounds[rd-1].get("teacher")):
            raise ValueError("Non-contiguous journal or missing review")
        verify_plan(row, names)
        for i, item in enumerate(row["models"], 1):
            path = config_path(pwa, rd, i)
            if path.is_file() and read_states(path) != expand(names, item["model"]):
                raise ValueError(f"State mismatch at {path}")
            if is_proposal(row):
                key = tuple(item["model"])
                if key in seen or counts.get(key, 0) > 1:
                    raise ValueError(f"Duplicate or exhausted model at {rd}: {key}")
                if item["prior_count"] != counts.get(key, 0):
                    raise ValueError(f"Inconsistent Student count at {rd}: {key}")
                seen.add(key)
                counts[key] = counts.get(key, 0) + 1
        if row["kind"] == "scan" and row["backend"] == "fast":
            model = tuple(row["models"][0]["model"])
            if model in scanned:
                raise ValueError("Repeated full scan baseline")
            if row["selection"]["method"] == "student_baseline":
                verify_queue(rounds[:rd], row)
            scanned.add(model)
        if row["backend"] == "tf_pwa":
            if not rd:
                raise ValueError("An original verification requires a prior fast result")
            prior = rounds[rd-1]
            guide = prior["teacher"]
            source = row["selection"]["source"]
            if row["kind"] == "single":
                expected = guide["choice"]
                eligible = History(rounds[:rd]).eligible("single_judge")
                if (source != expected["source"] or source not in eligible
                        or eligible[source]["model"] != row["models"][0]["model"]):
                    raise ValueError("Single verification must refer to an eligible fast fit")
            else:
                scan = next((r for r in rounds[:rd] if r["directory"] == source), None)
                if (not scan or scan["backend"] != "fast" or scan["kind"] != "scan"
                        or scan["models"][0]["model"] != row["models"][0]["model"]
                        or guide["signal"] != "verify_scan" or guide["choice"]["source"] != source):
                    raise ValueError("Scan verification must match the selected fast scan")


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
    memory = config/"memory"
    if memory.exists():
        paths.append(memory)
    moved = []
    try:
        for path in paths:
            target = dest/path.relative_to(pwa)
            path.rename(target)
            moved.append((path, target))
        if start and (dest/"config/memory").exists():
            shutil.copytree(dest/"config/memory", memory)
        old = dest/"config/audit"
        if old.exists():
            audit.mkdir()
            for path in old.iterdir():
                m = re.fullmatch(r"(student|baseline|output|jobs)_(\d+)\.(?:audit|guide)\.json", path.name)
                if (m and int(m[2]) < (start if m[1] in ("student", "baseline") else review)
                        or start and re.fullmatch(r"initial_\d+\.png|prior_\d+_\d+\.audit\.json", path.name)):
                    shutil.copy2(path, audit/path.name)
        save(pwa, names, rounds)
    except BaseException:
        for path, target in reversed(moved):
            if path in (memory, audit) and path.exists():
                shutil.rmtree(path)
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
    if args.resume == 0 or (args.resume is None and not args.auto_resume):
        if journal.exists() or select_file(pwa).exists() or result_directories(pwa) or (
                pwa/"config/audit").exists() or (pwa/"config/memory").exists() or state_file(pwa,"best").exists():
            backup(pwa, 0, 0, [], names)
        else:
            save(pwa, names, [])
        return []
    data = read_json(journal)
    if data.get("version") != 5:
        raise ValueError("Expected a version 5 journal. Start a new run.")
    if data["candidates"] != names:
        raise ValueError("Catalog order has changed since the saved fit")
    all_rows = data["rounds"]
    start = len(all_rows) if args.auto_resume else args.resume
    if start < 0 or start > len(all_rows):
        raise ValueError(f"Resume index must be between 0 and {len(all_rows)}")
    rounds = all_rows[:start]
    if rounds and rounds[0].get("criteria") != criteria(args):
        raise ValueError("Resume with the same thresholds, verification and round limits as the journal")
    verify_history(pwa, names, rounds)
    if args.auto_resume:
        # Do not let an API retry or a higher budget silently change an accepted review.
        # The authoritative journal can also repair a stale or missing derived index.
        save(pwa, names, rounds)
        return rounds
    if rounds:
        last = rounds[-1]
        if not completed(pwa, last, names, args.uncvg_thr):
            raise ValueError("Incomplete preceding fit. Use --auto-resume to finish its batch.")
        last.pop("teacher", None)
        last.pop("best", None)
    backup(pwa, start, max(start-1, 0), rounds, names)
    return rounds
