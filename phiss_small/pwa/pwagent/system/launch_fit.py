"""Run the repository's single-fit and one-wave add/drop drivers."""

import subprocess
from pathlib import Path

from pwagent.system.utils import (
    expand,
    read_json,
    read_states,
    select_file,
    state_file,
    state_key,
)
from pwagent.teacher.teacher_utils import fit_outcome, scan_members

PWA_DIR = Path(__file__).resolve().parents[2]


def completed(directory):
    if directory.name.startswith("output_"):
        return fit_outcome(directory) != "incomplete"
    members = scan_members(directory)
    return all(
        not any(member["states"].values()) or fit_outcome(folder) != "incomplete"
        for folder, member in members
    )


def launch_fit(pwa, rd, scan, args):
    ledger = read_json(select_file(pwa))
    entry = ledger["rounds"][rd]
    states = state_file(pwa, rd)
    if entry["rd"] != rd or state_key(read_states(states)) != state_key(
        expand(ledger["candidates"], entry["model"])
    ):
        raise ValueError(f"{states} differs from the selected model for round {rd}")
    if scan:
        directory = pwa / f"jobs_{rd}"
        script = "main_combine.sh"
        options = [
            "--all-file",
            pwa / "config/States_phiss_all.yaml",
            "--fix-file",
            states,
            "--jobs-root",
            directory,
        ]
    else:
        directory = pwa / f"output_{rd}"
        script = "main_single.sh"
        options = ["--states-file", states, "--output-dir", directory]
    cmd = [
        "bash",
        pwa / script,
        "--python-bin",
        args.python_bin,
        "--tf-pwa-root",
        args.tf_pwa_root,
        "--channel",
        "phiss",
        "--print-iter",
        str(args.print_iter),
        *options,
    ]
    proc = subprocess.run(cmd, check=False)
    # Exhausted random starts are valid negative evidence. Infrastructure failures are not.
    if proc.returncode not in (0, 1) or not directory.is_dir():
        proc.check_returncode()
    if not completed(directory):
        raise RuntimeError(f"Unfinished fit products in {directory}")
    return directory
