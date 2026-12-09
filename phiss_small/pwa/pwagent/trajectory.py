"""Journal of state choices, fit products and independent fit reviews."""

import json
import os
import re
from contextlib import contextmanager
from pathlib import Path
from uuid import uuid4

from analyze_api import read_yaml, write_json
from read_fit_product import GROUPS, fit_outcome, scan_members


def state_file(pwa, rd):
    return pwa / "config" / f"States_phiss_fix_{rd}.yaml"


def read_states(path):
    mapping = read_yaml(path)
    states = {}
    for group in GROUPS:
        names = mapping.get(group)
        if names is None:
            names = []
        if not isinstance(names, list) or not all(isinstance(n, str) for n in names):
            raise ValueError(f"Expected a list of state names for {group} in {path}")
        states[group] = names
    return states


def state_key(states):
    return tuple(tuple(sorted(states[group])) for group in GROUPS)


def complete_scan(fits, baseline, catalog):
    """Check both baselines and every physical one-wave edit, including charged pairs."""
    for op in ("add", "drop"):
        expected = set()
        for group in ("kstp", "kk"):
            names = baseline[group] if op == "drop" else set(catalog[group]) - set(baseline[group])
            for name in names:
                states = {g: set(baseline[g]) for g in GROUPS}
                states[group].symmetric_difference_update([name])
                if group == "kstp":
                    states["kstm"].symmetric_difference_update([name[:-1] + "m"])
                expected.add(state_key(states))
        members = {k.rsplit("/", 1)[-1]: v for k, v in fits.items() if f"/job_phiss_{op}/" in k}
        base = members.pop("combo_0000", None)
        if not base or base["operation"] != "baseline" or state_key(base["states"]) != state_key(baseline):
            return False
        actual = {state_key(v["states"]) for v in members.values() if v["operation"] == op}
        if actual != expected or len(members) != len(expected):
            return False
    return True


def result_directories(pwa):
    found = {}
    for path in pwa.iterdir():
        match = re.fullmatch(r"(?:output|jobs)_(0|[1-9]\d*)", path.name)
        if match and path.is_dir():
            found.setdefault(int(match[1]), []).append(path)
    return found


@contextmanager
def workflow_lock(pwa):
    """Serialize writers to the journal and the shared, numbered fit directories."""
    path = pwa / "config" / ".pwagent.lock"
    with path.open("a+b") as stream:
        try:
            if os.name == "nt":
                import msvcrt
                stream.seek(0)
                msvcrt.locking(stream.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl
                fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError as exc:
            raise RuntimeError(f"Cannot acquire the workflow lock {path}: {exc}") from exc
        yield  # Closing the file releases the OS lock, also after an interruption.


def prior_models(pwa, folders):
    """Remember completed numbered runs before their output slots can be reused."""
    seen = {}
    for folder in folders:
        kind, rd = folder.name.split("_")
        if kind == "output":
            source = state_file(pwa, int(rd))
            if source.is_file() and fit_outcome(folder) != "incomplete":
                states = read_states(source)
                seen[state_key(states)] = states
        elif all((folder / f"job_phiss_{op}" / "combos.txt").is_file() for op in ("add", "drop")):
            modes = ("add", "drop", "review") if (folder / "job_phiss_review" / "combos.txt").is_file() else ("add", "drop")
            for path, member in scan_members(folder, modes):
                if fit_outcome(path) != "incomplete":
                    seen[state_key(member["states"])] = member["states"]
    return list(seen.values())


def scanned_baselines(pwa):
    baselines = {}
    folders = [pwa / "jobs", *(p for group in result_directories(pwa).values() for p in group
                                if p.name.startswith("jobs_"))]
    for folder in folders:
        for op in ("add", "drop"):
            baseline = folder / f"job_phiss_{op}" / "combo_0000"
            if (baseline / "States.yaml").is_file() and fit_outcome(baseline) != "incomplete":
                states = read_states(baseline / "States.yaml")
                baselines[state_key(states)] = states
    return baselines


class Trajectory:
    def __init__(self, pwa, resume):
        self.pwa = Path(pwa)
        self.path = self.pwa / "config" / "States_phiss_trajectory.json"
        if resume and self.path.is_file():
            self.data = json.loads(self.path.read_text(encoding="utf-8"))
        else:
            existing = [] if resume else [p for paths in result_directories(self.pwa).values() for p in paths]
            self.data = {"run_id": str(uuid4()), "previously_fitted": prior_models(self.pwa, existing),
                         "rounds": []}
        inventory = scanned_baselines(self.pwa)
        for states in self.data.get("scanned_baselines", []):
            inventory[state_key(states)] = states
        self.data["scanned_baselines"] = list(inventory.values())

    @property
    def rounds(self):
        return self.data["rounds"]

    def save(self):
        write_json(self.path, self.data)

    def begin(self, rd, mode):
        if rd < 0:
            raise ValueError("Round numbers must be nonnegative")
        if rd < len(self.rounds):
            row = self.rounds[rd]
            if row["mode"] != mode:
                raise ValueError(f"Round {rd} belongs to {row['mode']}")
            return row
        expected = self.rounds[-1]["next_mode"] if self.rounds else "single_init"
        if rd != len(self.rounds) or expected != mode:
            raise ValueError(f"Expected round {len(self.rounds)} in mode {expected}")
        begin = self.rounds[-1]["begin_rd"] if rd and self.rounds[-1]["mode"] == mode else rd
        row = {"rd": rd, "mode": mode, "begin_rd": begin}
        self.rounds.append(row)
        self.save()
        return row

    def seen(self):
        seen = {state_key(s) for s in self.data["previously_fitted"]}
        for row in self.rounds:
            for result in row.get("fits", {}).values():
                if result["outcome"] != "incomplete":
                    seen.add(state_key(result["states"]))
        return seen

    def eligible(self, mode):
        eligible_by_state = {}
        exploratory = {}
        for row in self.rounds:
            assessment = row.get("review", row.get("analysis", {}))
            if row["mode"] != mode or "projection_checks" not in assessment:
                continue
            fits = self.rounds[row["rd"] - 1].get("fits", {})
            baseline_clear = assessment["baseline_single_passed"]
            cleared_variants = {state_key(fits[k]["states"]) for k, v in assessment.get("candidates", {}).items()
                                if k in fits and v["single_fit"] == "pass"}
            for key, fit in fits.items():
                if mode == "single_judge" and fit["success"]:
                    exploratory[key] = fit
                clear = (baseline_clear if fit.get("operation", "baseline") == "baseline"
                         else state_key(fit["states"]) in cleared_variants)
                model = state_key(fit["states"])
                if clear and fit["success"]:
                    eligible_by_state.setdefault(model, {})[key] = fit
                else:
                    # A later rejected repeat invalidates earlier passing sources for this model.
                    eligible_by_state.pop(model, None)
        # A capped single stage may still scan a rejected fit to isolate the bad wave.
        # The final ranking must never promote such a baseline to the best result.
        return {key: fit for sources in eligible_by_state.values() for key, fit in sources.items()} or exploratory

