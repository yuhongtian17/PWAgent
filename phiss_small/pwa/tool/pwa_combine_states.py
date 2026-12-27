#!/usr/bin/env python3
"""Prepare both one-state scans before main_combine.sh starts fitting."""

import argparse
import filecmp
import json
import shutil
from pathlib import Path

import yaml

from fit_witherr_fs import clear_fit_results


# Neutral states vary individually. The positive and negative members vary together.
CHANNEL_GROUPS = {
    "phiss": ("kk", "kstp", "kstm"),
    "omgss": ("kk", "kstp", "kstm"),
    "omguu": ("pipi", "bp", "bm"),
}


def read_states(path, groups):
    with path.open(encoding="utf-8") as stream:
        states = yaml.safe_load(stream)
    if not isinstance(states, dict):
        raise ValueError(f"{path}: expected a mapping of groups to state lists")
    for group in groups:
        states.setdefault(group, [])
    for group, names in states.items():
        if names is None:
            states[group] = []
        elif not isinstance(names, list) or not all(isinstance(s, str) and s for s in names):
            raise ValueError(f"{path}: {group} must be a list of state names")
        elif len(set(names)) != len(names):
            raise ValueError(f"{path}: duplicate state in {group}")

    return states


def logical_states(states, groups):
    single, positive, negative = groups
    for name in states[single]:
        yield name, ((single, name),)
    unpaired = set(states[negative])
    for name in states[positive]:
        core = name[:-1]
        partner = core + "m"
        if name.endswith("p") and partner in unpaired:
            unpaired.remove(partner)
            yield core, ((positive, name), (negative, partner))
        else:
            yield name, ((positive, name),)
    for name in states[negative]:
        if name in unpaired:
            yield name, ((negative, name),)


def combinations(baseline, mode, targets):
    yield "baseline", "baseline", baseline
    for name, members in targets:
        states = {group: names.copy() for group, names in baseline.items()}
        for group, member in members:
            if mode == "add":
                states[group].append(member)
            else:
                states[group].remove(member)
        yield mode, name, states


def write_job(job_dir, combos, templates):
    job_dir.mkdir(parents=True, exist_ok=True)
    (job_dir / "significance.json").unlink(missing_ok=True)
    rows = ["# combo_id\ttype\ttarget\tstates\n"]
    for index, (kind, target, states) in enumerate(combos):
        combo_id = f"combo_{index:04d}"
        combo_dir = job_dir / combo_id
        combo_dir.mkdir(exist_ok=True)
        states_file = combo_dir / "States.yaml"
        states_yaml = yaml.safe_dump(states, allow_unicode=True, sort_keys=False)
        rows.append(f"{combo_id}\t{kind}\t{target}\t{json.dumps(states, ensure_ascii=False)}\n")
        log = combo_dir / "fit.log"
        if log.is_file() or (combo_dir / "final_params.json").is_file():
            same_states = states_file.is_file() and states_file.read_text(encoding="utf-8") == states_yaml
            same_templates = all(
                (combo_dir / src.name).is_file()
                and filecmp.cmp(src, combo_dir / src.name, shallow=False)
                for src in templates
            )
            if same_states and same_templates:
                continue
            # This stable combo ID is being assigned new inputs.
            clear_fit_results(combo_dir)
            log.unlink(missing_ok=True)
        for source in templates:
            shutil.copy2(source, combo_dir / source.name)
        states_file.write_text(states_yaml, encoding="utf-8")

    with (job_dir / "combos.txt").open("w", encoding="utf-8", newline="\n") as stream:
        stream.writelines(rows)
    print(f"Generated {len(rows) - 1} combinations in {job_dir}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--channel", choices=CHANNEL_GROUPS, required=True)
    parser.add_argument("--all-file", type=Path, required=True)
    parser.add_argument("--fix-file", type=Path, required=True)
    parser.add_argument("--jobs-root", type=Path, required=True)
    args = parser.parse_args()

    tool_dir = Path(__file__).resolve().parent
    config_dir = tool_dir.parent / "config"
    templates = (
        config_dir / f"config_{args.channel}.yaml",
        config_dir / "Resonances.yaml",
        tool_dir / "fit_witherr_fs.py",
        tool_dir / "run_fit_witherr_fs.sh",
    )
    for source in templates:
        if not source.is_file():
            parser.error(f"template not found: {source}")

    groups = CHANNEL_GROUPS[args.channel]
    baseline = read_states(args.fix_file, groups)
    candidates = read_states(args.all_file, groups)
    additions = {
        group: [name for name in candidates[group] if name not in baseline[group]]
        for group in groups
    }
    for mode, pool in (("add", additions), ("drop", baseline)):
        job_dir = args.jobs_root / f"job_{args.channel}_{mode}"
        write_job(job_dir, combinations(baseline, mode, logical_states(pool, groups)), templates)


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError, yaml.YAMLError) as exc:
        raise SystemExit(str(exc)) from exc
