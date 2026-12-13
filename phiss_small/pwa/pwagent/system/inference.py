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
from pwagent.system.json_writer import write_json
from pwagent.system.launch_fit import PWA_DIR, launch_fit
from pwagent.system.resume import next_stage, prepare
from pwagent.system.utils import (
    DEFAULT_API_KEY,
    DEFAULT_API_MODEL,
    DEFAULT_API_URL,
    candidate_names,
    read_states,
    state_file,
    trajectory_file,
    workflow_lock,
)
from pwagent.teacher.teacher_main import review


def infer(args, pwa=PWA_DIR):
    pwa = Path(pwa).resolve()
    if min(args.single_judge_max_rd, args.combine_judge_max_rd, args.print_iter) < 0:
        raise ValueError("Round limits and print interval must be nonnegative")
    if args.max_attempts < 1 or not math.isfinite(args.timeout) or args.timeout <= 0:
        raise ValueError("Set a positive max_attempts and finite positive timeout")
    if not all(map(math.isfinite, (args.cvg_thr, args.states_thr))):
        raise ValueError("Both judgment thresholds must be finite")
    if not args.api_model.strip():
        raise ValueError("Supply an API model name")
    if args.data_dir is None:
        args.data_dir = pwa.parent / "dat"
    with workflow_lock(pwa):
        needs_api = (
            args.resume is not None
            or args.auto_resume
            or not state_file(pwa, "init").is_file()
        )
        if needs_api and (not args.api_key.strip() or args.api_key == DEFAULT_API_KEY):
            raise ValueError("Supply a provider key with --api-key or PWA_API_KEY")
        names = candidate_names(read_states(pwa / "config/States_phiss_all.yaml"))
        trajectory, directory = prepare(pwa, names, args)
        rounds = trajectory["rounds"]
        while True:
            rd = len(rounds)
            stage = next_stage(rd, directory) if rd else "single_init"
            row = {"rd": rd, "analysis_stage": stage}
            rounds.append(row)
            print(f"Round {rd}: {stage}", flush=True)
            signal = "init"
            if directory is not None:
                prior_count = sum(r["analysis_stage"] == stage for r in rounds[:-1])
                capped = stage.endswith("_judge") and prior_count >= getattr(
                    args, stage + "_max_rd"
                )
                guide = review(pwa, rd, stage, directory, capped, args)
                signal = guide["signal"]
                keys = (
                    "signal",
                    "summary",
                    "suggestions",
                    "fits",
                    "effects",
                    "required_edit",
                    "uncertain_count",
                    "state_count",
                    "uncertain_is_minority",
                )
                row["teacher"] = {k: guide[k] for k in keys if k in guide}
                row["teacher"]["guide"] = directory.name + ".guide.json"
                write_json(trajectory_file(pwa), trajectory)
            row["student"] = choose(pwa, rd, stage, directory, signal, args)
            write_json(trajectory_file(pwa), trajectory)
            if stage == "combine_judge" and signal in ("pass", "limit"):
                best = state_file(pwa, "best")
                print(f"Best configuration: {best}", flush=True)
                return best
            scan = (
                stage == "combine_judge"
                or stage == "single_judge"
                and signal in ("pass", "limit")
            )
            directory = launch_fit(pwa, rd, scan, args)
            row["directory"] = directory.name
            write_json(trajectory_file(pwa), trajectory)


def parser():
    cli = argparse.ArgumentParser(description=__doc__)
    resume = cli.add_mutually_exclusive_group()
    resume.add_argument(
        "--resume", type=int, metavar="RD", help="Restart the Teacher at round RD"
    )
    resume.add_argument(
        "--auto-resume", action="store_true", help="Restart after the last numbered fit"
    )
    cli.add_argument("--single_judge_max_rd", type=int, default=50)
    cli.add_argument("--combine_judge_max_rd", type=int, default=5)
    cli.add_argument("--cvg_thr", type=float, default=0.2)
    cli.add_argument("--states_thr", type=float, default=0.2)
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
