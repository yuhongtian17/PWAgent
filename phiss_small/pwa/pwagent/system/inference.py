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

from pwagent.student.student_main import choose
from pwagent.system.history import used
from pwagent.system.json_writer import write_states
from pwagent.system.launch_fit import PWA_DIR, completed, launch_fit, plan
from pwagent.system.resume import prepare, save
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
    if row["kind"] == "scan" and signal == "pass":
        model = row["models"][0]["model"]
        if row["backend"] == "fast":
            if not args.verify_scan:
                return None
            return reuse(rd, stage, "scan", "tf_pwa", model, "verify_scan", row["directory"])
        previous = rounds[-2]
        if (previous["kind"] != "scan" or previous["backend"] != "fast"
                or previous["teacher"]["signal"] != "pass"
                or previous["models"][0]["model"] != model):
            raise ValueError("A passing reference scan requires a matching passing fast scan")
        return None
    if signal == "fallback":
        choice = guide["choice"]
        return reuse(rd, "combine_judge", "scan", "fast", choice["model"],
                     "single_limit", choice["source"])
    if signal == "selected":
        model = guide["choice"]["model"]
        if stage == "single_judge":
            return reuse(rd, stage, "single", "tf_pwa", model, "verify_single", guide["choice"]["source"])
        return reuse(rd, stage, "scan", "fast", model, "best_overall", guide["choice"]["source"])
    if signal == "verified" and stage == "single_judge":
        source = guide["verified_source"]
        return reuse(rd, "combine_judge", "scan", "fast", source["model"], "verified", source["id"])
    if signal != "retry":
        raise ValueError(f"Unexpected {stage} signal {signal}")
    if used(rounds, stage) >= getattr(args, stage + "_max_rd"):
        raise RuntimeError(f"{stage} reached its proposal limit. No passing scan, no best YAML written.")
    return plan(rd, stage, "single", "fast", choose(pwa, names, rounds, args))


def infer(args, pwa=PWA_DIR):
    pwa = Path(pwa).resolve()
    if min(args.single_judge_max_rd, args.combine_judge_max_rd, args.print_iter) < 0:
        raise ValueError("Round limits and print interval must be nonnegative")
    if args.single_judge_max_rd > 30 or args.combine_judge_max_rd > 5:
        raise ValueError("Proposal limits must be at most 30 (single) and 5 (combine)")
    if args.max_attempts < 1 or not math.isfinite(args.timeout) or args.timeout <= 0:
        raise ValueError("Set a positive max_attempts and finite positive timeout")
    if not all(map(math.isfinite, (args.cvg_thr, args.states_thr))):
        raise ValueError("Both judgment thresholds must be finite")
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
        while True:
            if not rounds or "teacher" in rounds[-1]:
                row = next_batch(pwa, names, rounds, args)
                if row is None:
                    best = state_file(pwa, "best")
                    winner = rounds[-1]["models"][0]["model"]
                    write_states(best, expand(names, winner))
                    rounds[-1]["best"] = best.name
                    save(pwa, names, rounds)
                    print(f"Best configuration: {best}")
                    return best
                rounds.append(row)
                save(pwa, names, rounds)
            row = rounds[-1]
            print(f"Round {row['rd']}: {row['analysis_stage']} {row['kind']} "
                  f"{row['backend']} ({len(row['models'])} model(s))", flush=True)
            if not completed(pwa, row, names, args.cvg_thr):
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
        "--auto-resume", action="store_true", help="Complete and reassess the last journaled batch"
    )
    cli.add_argument("--single_judge_max_rd", type=int, default=30)
    cli.add_argument("--combine_judge_max_rd", type=int, default=5)
    cli.add_argument("--verify-scan", action="store_true",
                     help="Require a matching passing tf-pwa scan before saving the best model")
    cli.add_argument("--cvg_thr", type=float, default=0.2)
    cli.add_argument("--states_thr", type=float, default=0.2)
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
