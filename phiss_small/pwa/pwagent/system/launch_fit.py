"""Dispatch standalone batches and add/drop manifests to the two independent fitters."""
from pathlib import Path
import subprocess

from pwagent.system.history import model_id
from pwagent.system.json_writer import write_states
from pwagent.system.utils import expand, read_states, state_file
from pwagent.teacher.teacher_utils import fit_outcome, fit_records, scan_members

PWA_DIR = Path(__file__).resolve().parents[2]


def config_path(pwa, rd, i):
    return state_file(pwa, f"{rd}_{i:04d}")


def plan(rd, stage, kind, backend, selection):
    models = selection["models"]
    directory = f"jobs_{rd}" if kind == "scan" else f"output_{rd}"
    items = []
    for i, model in enumerate(models, 1):
        ident = directory if kind == "scan" else f"{directory}/model_{i:04d}"
        items.append({**model, "model_id": model_id(model["model"]), "id": ident})
    return {"rd": rd, "analysis_stage": stage, "kind": kind, "backend": backend,
            "directory": directory, "models": items,
            "selection": {k: v for k,v in selection.items() if k != "models"}}


def verify_plan(row, names):
    if row["kind"] not in ("scan", "single") or row["backend"] not in ("fast", "tf_pwa"):
        raise ValueError("Unknown fit plan")
    n = len(row["models"])
    only_one = row["kind"] == "scan" or row["backend"] == "tf_pwa" or row["selection"].get("method") == "copy_init"
    if not 1 <= n <= len(names) + 1 or (only_one and n != 1):
        raise ValueError("Invalid fit batch size")
    ids = []
    for m in row["models"]:
        if not m["model"] or sorted(m["model"]) != m["model"]:
            raise ValueError("Empty or unordered fit model")
        if m.get("model_id") != model_id(m["model"]):
            raise ValueError(f"Plan ID does not match waves at {m['id']}")
        expand(names, m["model"])
        ids.append({"model": m["model"]})
    canonical = plan(row["rd"], row["analysis_stage"], row["kind"], row["backend"], {"models": ids})
    if row["directory"] != canonical["directory"] or any(
        m["id"] != c["id"] for m,c in zip(row["models"], canonical["models"])
    ):
        raise ValueError("Invalid fit directory in saved plan")


def prepare_tasks(pwa, row, names, args):
    verify_plan(row, names)
    tasks = []
    for i, item in enumerate(row["models"], 1):
        path = config_path(pwa, row["rd"], i)
        target = expand(names, item["model"])
        if path.exists() and read_states(path) != target:
            raise ValueError(f"Fit model differs from {path}")
        write_states(path, target)
        tasks.append((path, pwa/item["id"]))
    if row["kind"] == "single":
        return tasks
    root = pwa/row["directory"]
    subprocess.run([args.python_bin, "-B", pwa/"tool/pwa_combine_states.py",
                    "--channel", "phiss", "--all-file", pwa/"config/States_phiss_all.yaml",
                    "--fix-file", tasks[0][0], "--jobs-root", root], check=True)
    return [(d/"States.yaml", d) for d, meta in scan_members(root) if any(meta["states"].values())]


def completed(pwa, row, names, threshold):
    if row["kind"] == "single":
        return all(fit_outcome(pwa/m["id"]) != "incomplete" for m in row["models"])
    root = pwa/row["directory"]
    if not all((root/f"job_phiss_{op}/combos.txt").is_file() for op in ("add", "drop")):
        return False
    records = fit_records(root, names, row["models"][0]["model"], threshold)
    return all(not f["model"] or f["outcome"] != "incomplete" for f in records.values())


def launch_fit(pwa, row, names, args):
    tasks = prepare_tasks(pwa, row, names, args)
    todo = [(s,d) for s,d in tasks if fit_outcome(d) == "incomplete"]
    common = ["--tf-pwa-root", args.tf_pwa_root, "--print-iter", str(args.print_iter)]
    if todo and row["backend"] == "fast":
        cmd = [args.python_bin, "-Bu", pwa/"fast_tf_pwa/fit.py", *common]
        if args.gpus:
            cmd.extend(["--gpus", args.gpus])
        for states, directory in todo:
            cmd.extend(["--states-file", states, "--output-dir", directory])
        proc = subprocess.run(cmd, check=False)
        if proc.returncode not in (0, 1):
            proc.check_returncode()
    elif todo:
        for states, directory in todo:
            folder = directory if row["kind"] == "scan" else pwa/"tool"
            script = folder/"run_fit_witherr_fs.sh"
            proc = subprocess.run(["bash", script, "--python-bin", args.python_bin,
                                   "--channel", "phiss", *common, "--states-file", states,
                                   "--output-dir", directory], check=False)
            if proc.returncode not in (0, 1) or fit_outcome(directory) == "incomplete":
                proc.check_returncode()
    if not completed(pwa, row, names, args.uncvg_thr):
        raise RuntimeError(f"Incomplete {row['directory']}. Inspect fit.log and use --auto-resume.")
