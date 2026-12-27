#!/usr/bin/env python3
"""Coordinate the System, Teacher and Student stages of resonance selection."""

import argparse
import math
import os
import subprocess
import sys
from pathlib import Path

import yaml

# Allow the documented script entry point as well as python -m pwagent.system.inference.
if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from pwagent.student.student_main import choose, select_baseline
from pwagent.system.history import used
from pwagent.system.memory import knowledge
from pwagent.system.json_writer import write_states
from pwagent.system.launch_fit import PWA_DIR, completed, launch_fit, plan
from pwagent.system.resume import criteria, prepare, save
from pwagent.system.utils import (
    DEFAULT_API_KEY, DEFAULT_API_MODEL, DEFAULT_API_URL,
    candidate_names, expand, read_states, state_file, workflow_lock,
)
from pwagent.teacher.teacher_main import review


def reuse(rd, stage, kind, backend, model, reason, source):
    return plan(rd, stage, kind, backend, {
        "method": reason, "source": source, "models": [{"edit": [], "model": model}],
    })


def next_batch(pwa, names, rounds, args):
    rd = len(rounds)
    if not rd:
        return plan(0, "single_init", "single", "fast", choose(pwa, names, rounds, args))
    row = rounds[-1]
    guide = row["teacher"]
    stage = guide["analysis_stage"]
    signal = guide["signal"]
    if signal in ("pass", "best_effort"):
        if signal == "pass" and args.verify_scan:
            check = guide["scan_status"][guide["choice"]["source"]]
            if not check["passed"] or not check.get("original", {}).get("passed"):
                raise ValueError("A strict result requires both matching scans to pass")
        return None
    if signal == "choose_baseline":
        return plan(rd, stage, "scan", "fast", select_baseline(pwa, names, rounds, args))
    if signal in ("selected", "verified", "fallback", "verify_scan"):
        choice = guide["choice"]
        kind, backend = {
            "selected": ("single", "tf_pwa"), "verified": ("scan", "fast"),
            "fallback": ("scan", "fast"), "verify_scan": ("scan", "tf_pwa"),
        }[signal]
        return reuse(rd, "combine_judge" if kind == "scan" else "single_judge", kind,
                     backend, choice["model"], signal, choice["source"])
    if signal != "retry":
        raise ValueError(f"Unexpected {stage} signal {signal}")
    if used(rounds, stage) >= getattr(args, stage + "_max_rd"):
        raise ValueError(f"Journal conflicts with {stage} limit. Restore the original limits.")
    return plan(rd, stage, "single", "fast", choose(pwa, names, rounds, args))


def infer(args, pwa=PWA_DIR):
    pwa = Path(pwa).resolve()
    if min(args.single_judge_max_rd, args.combine_judge_max_rd, args.print_iter) < 0:
        raise ValueError("Round limits and print interval must be nonnegative")
    if args.max_attempts < 1 or not math.isfinite(args.timeout) or args.timeout <= 0:
        raise ValueError("Set a positive max_attempts and finite positive timeout")
    if not math.isfinite(args.uncvg_thr) or args.uncvg_thr > 1:
        raise ValueError("uncvg_thr must be finite and at most 1")
    for value in (args.sigma_add_thr, args.sigma_drop_thr):
        if not math.isfinite(value) or value < 0:
            raise ValueError("Sigma thresholds must be finite and nonnegative")
    for value in (args.unctn_add_thr, args.unctn_drop_thr):
        if not 0 < value <= 1:
            raise ValueError("Uncertain fractions must have limits in (0, 1]")
    if not args.api_model.strip():
        raise ValueError("Supply an API model name")
    if args.data_dir is None:
        args.data_dir = pwa.parent / "dat"
    with workflow_lock(pwa):
        needs_key = args.auto_resume or args.resume is not None or not state_file(pwa, "init").is_file()
        if needs_key and (not args.api_key.strip() or args.api_key == DEFAULT_API_KEY):
            raise ValueError("Supply a provider key with --api-key or PWA_API_KEY")
        names = candidate_names(read_states(pwa / "config/States_phiss_all.yaml"))
        rounds = prepare(pwa, names, args)
        if not rounds:
            knowledge(pwa, names, args)
        while True:
            if not rounds or "teacher" in rounds[-1]:
                row = next_batch(pwa, names, rounds, args)
                if row is None:
                    best = state_file(pwa, "best")
                    guide = rounds[-1]["teacher"]
                    winner = guide["choice"]["model"]
                    print(f"Final {guide['signal']} from {guide['choice']['source']}: "
                          f"{guide['choice']['rationale']}")
                    write_states(best, expand(names, winner))
                    rounds[-1]["best"] = best.name
                    save(pwa, names, rounds)
                    print(f"Best configuration: {best}")
                    return best
                if not rounds:
                    row["criteria"] = criteria(args)
                rounds.append(row)
                save(pwa, names, rounds)
            row = rounds[-1]
            print(f"Round {row['rd']}: {row['analysis_stage']} {row['kind']} "
                  f"{row['backend']} ({len(row['models'])} model(s))", flush=True)
            if not completed(pwa, row, names, args.uncvg_thr):
                launch_fit(pwa, row, names, args)
            row["teacher"] = review(pwa, names, rounds, args)
            save(pwa, names, rounds)


def parser():
    cli = argparse.ArgumentParser(description=__doc__)
    resume = cli.add_mutually_exclusive_group()
    resume.add_argument(
        "--resume", type=int, metavar="RD", help="Reassess completed batch RD-1 (0 starts over)"
    )
    resume.add_argument(
        "--auto-resume", action="store_true", help="Continue from the first unfinished fit, review or selection"
    )
    cli.add_argument("--single_judge_max_rd", type=int, default=30)
    cli.add_argument("--combine_judge_max_rd", type=int, default=10)
    cli.add_argument("--verify-scan", action="store_true",
                     help="Require a matching passing tf-pwa scan for a strict result")
    cli.add_argument("--uncvg_thr", type=float, default=0.2)
    cli.add_argument("--sigma_drop_thr", type=float, default=3.0)
    cli.add_argument("--sigma_add_thr", type=float, default=5.0)
    cli.add_argument("--unctn_drop_thr", type=float, default=0.2)
    cli.add_argument("--unctn_add_thr", type=float, default=0.2)
    cli.add_argument("--gpus", default="", help="Comma-separated GPU IDs for fast batches")
    cli.add_argument("--max_attempts", type=int, default=10)
    cli.add_argument(
        "--api-url", default=os.environ.get("PWA_API_URL", DEFAULT_API_URL)
    )
    cli.add_argument(
        "--api-key", default=os.environ.get("PWA_API_KEY", DEFAULT_API_KEY)
    )
    cli.add_argument(
        "--api-model", default=os.environ.get("PWA_API_MODEL", DEFAULT_API_MODEL)
    )
    cli.add_argument("--timeout", type=float, default=180)
    cli.add_argument("--data-dir", type=Path)
    cli.add_argument(
        "--tf-pwa-root",
        default=os.environ.get("TF_PWA_ROOT", str(PWA_DIR.parents[1] / "tf-pwa")),
    )
    cli.add_argument(
        "--python-bin", default=os.environ.get("PYTHON_BIN", sys.executable)
    )
    cli.add_argument(
        "--print-iter", type=int, default=os.environ.get("PRINT_ITER", "100")
    )
    return cli


if __name__ == "__main__":
    try:
        infer(parser().parse_args())
    except (
        ValueError,
        OSError,
        RuntimeError,
        subprocess.CalledProcessError,
        yaml.YAMLError,
    ) as exc:
        sys.exit(f"inference: {exc}")
