"""Read tf-pwa fit products and prepare labelled numerical and visual evidence."""

import base64
import csv
import json
import math
import re
from collections import deque
from statistics import median

import numpy as np
import yaml
from pwagent.system.utils import GROUPS, difference, expand, model_ids, state_key

TRIAL = re.compile(r"^Fit (\d+)/(\d+): success=(True|False), NLL=(\S+)", re.I)
DEFAULT_UNCVG_THR = 0.2


def number(value):
    try:
        value = float(value)
    except (TypeError, ValueError, OverflowError):
        return None
    return value if math.isfinite(value) else None


def read_trials(directory, include_starts=False, uncvg_thr=DEFAULT_UNCVG_THR):
    path = directory / "fit.log"
    trials, tail = {}, deque(maxlen=6)
    total = 25
    if path.is_file():
        with path.open(encoding="utf-8", errors="replace") as stream:
            for raw in stream:
                line = raw.strip()
                if line:
                    tail.append(line[:300])
                match = TRIAL.match(line)
                if match:
                    index, total_text, success, value = match.groups()
                    index, expected = int(index), int(total_text)
                    if 1 <= index <= expected:
                        total = expected
                        trials[index] = (success.lower() == "true", number(value))
    minima = [v for success, v in trials.values() if success and v is not None]
    failed = len(trials) - len(minima)
    missing = total - len(trials)
    summary = {
        "expected": total,
        "reported": len(trials),
        "converged": len(minima),
        "failed": failed,
        "failed_fraction": failed / total if not missing else None,
        "converged_nll_min_median_max": [min(minima), median(minima), max(minima)]
        if minima
        else [],
    }
    if minima:
        best = min(minima)
        summary["near_best"] = sum(v - best <= 1e-3 for v in minima)
        summary["lower_failed"] = sum(not ok and v is not None and v < best - 1e-3
                                      for ok, v in trials.values())
    if uncvg_thr > 0:
        # Missing outcomes bound the final failure fraction from below and above.
        if failed / total >= uncvg_thr:
            status = "present"
        elif (failed + missing) / total < uncvg_thr:
            status = "absent"
        else:
            status = "uncertain"
        summary["nonconvergence"] = status
    if include_starts:
        summary["starts"] = [
            {"index": i, "success": success, "nll": nll}
            for i, (success, nll) in sorted(trials.items())
        ]
    return summary, list(tail)


def fit_metrics(directory):
    """final_params.json is written last by the fitting tool."""
    path = directory / "final_params.json"
    status = {}
    problem = None
    if path.is_file():
        try:
            with path.open(encoding="utf-8") as stream:
                status = json.load(stream)["status"]
            if not isinstance(status, dict):
                raise ValueError("Expected a status object")
        except (ValueError, KeyError, TypeError) as exc:
            status, problem = {}, f"Unreadable final_params.json: {exc}"
    nll, k = number(status.get("NLL")), number(status.get("Ndf"))
    if k is not None and k >= 0 and k.is_integer():
        k = int(k)
    else:
        k = None
    valid = status.get("success") is True and nll is not None and k is not None
    metrics = {
        "success": valid,
        "nll": nll,
        "free_parameters": k,
        "aic": 2 * (nll + k) if valid else None,
    }
    if problem:
        metrics["result_error"] = problem
    return metrics


def classify_fit(metrics, trials, tail):
    if metrics["success"]:
        return "fitted"
    if trials["reported"] == trials["expected"] and trials["reported"]:
        if not trials["converged"]:
            return "nonconverged"
        if any(
            "LinAlgError:" in line or "FloatingPointError:" in line for line in tail
        ):
            return "numerical_failure"
    return "incomplete"


def fit_outcome(directory):
    metrics = fit_metrics(directory)
    if metrics["success"]:
        return "fitted"
    return classify_fit(metrics, *read_trials(directory))


def fraction_table(path):
    if not path.is_file():
        return {}
    with path.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.reader(stream)
        columns = next(reader, [])[1:]
        cells = {}
        for row in reader:
            if not row:
                continue
            for name, text in zip(columns, row[1:], strict=True):
                value = number(text)
                if value is not None:
                    cells[tuple(sorted((row[0], name)))] = value
    return cells


def fraction_summary(directory):
    values = fraction_table(directory / "fit_frac.csv")
    if not values:
        return None
    errors = fraction_table(directory / "fit_frac_err.csv")
    components = [pair for pair in values if pair[0] == pair[1]]
    interference = [pair for pair in values if pair[0] != pair[1]]

    def entries(pairs):
        return [
            {"waves": list(pair), "fraction": values[pair], "error": errors.get(pair)}
            for pair in pairs
        ]

    ranked = sorted(components, key=values.get, reverse=True)
    negative = sorted((p for p in interference if values[p] < 0), key=values.get)
    return {
        "diagonal_sum": sum(values[p] for p in components),
        "interference_sum": sum(values[p] for p in interference),
        "components": entries(ranked),
        "largest_cancellations": entries(negative),
    }


def covariance_summary(directory):
    path = directory / "error_matrix.npy"
    if not path.is_file():
        return None
    cov = np.load(path, allow_pickle=False)
    if cov.ndim != 2 or cov.shape[0] != cov.shape[1] or not np.isfinite(cov).all():
        return {"valid": False}
    if not cov.size:
        return {"dimension": 0}
    values = np.linalg.eigvalsh((cov + cov.T) / 2)
    diag = cov.diagonal()
    info = {
        "dimension": len(diag),
        "minimum_eigenvalue": float(values[0]),
        "condition_number": number(np.linalg.cond(cov)),
    }
    if (diag > 0).all() and len(diag) > 1:
        corr = np.abs(cov / np.sqrt(diag[:, None] * diag[None, :]))
        np.fill_diagonal(corr, 0)
        info["largest_absolute_parameter_correlation"] = float(corr.max())
    return info


def read_fit_product(directory, uncvg_thr=DEFAULT_UNCVG_THR):
    metrics = fit_metrics(directory)
    trials, tail = read_trials(directory, include_starts=True, uncvg_thr=uncvg_thr)
    try:
        covariance = covariance_summary(directory)
    except (ValueError, EOFError, np.linalg.LinAlgError) as exc:
        covariance = {"read_error": str(exc)}
    return {
        **metrics,
        "outcome": classify_fit(metrics, trials, tail),
        "random_starts": trials,
        "fractions": fraction_summary(directory),
        "endpoints_available": (directory / "endpoints.json").is_file(),
        "covariance": covariance,
    }


def scan_members(jobs_dir):
    """The scan manifests specify the active combinations, including both baselines."""
    members = []
    for mode in ("add", "drop"):
        job = jobs_dir / f"job_phiss_{mode}"
        if not job.is_dir():
            continue
        manifest = job / "combos.txt"
        pattern = r"combo_\d+"
        if not manifest.is_file():
            # A transferred scan may contain the fitted snapshots alone.
            for folder in sorted(job.iterdir()):
                if (
                    not re.fullmatch(pattern, folder.name)
                    or not (folder / "States.yaml").is_file()
                ):
                    continue
                states = yaml.safe_load(
                    (folder / "States.yaml").read_text(encoding="utf-8")
                )
                kind = "baseline" if folder.name == "combo_0000" else mode
                members.append(
                    (
                        folder,
                        {
                            "id": f"{job.name}/{folder.name}",
                            "operation": kind,
                            "target": None,
                            "states": states,
                        },
                    )
                )
            continue
        with manifest.open(encoding="utf-8") as stream:
            for line in stream:
                if not line.strip() or line.startswith("#"):
                    continue
                ident, kind, target, states_json = line.rstrip("\r\n").split("\t", 3)
                if not re.fullmatch(pattern, ident) or kind not in ("baseline", mode):
                    raise ValueError(f"Invalid combo in {manifest}: {ident}, {kind}")
                directory = job / ident
                states = json.loads(states_json)
                snapshot = directory / "States.yaml"
                if (
                    snapshot.is_file()
                    and yaml.safe_load(snapshot.read_text(encoding="utf-8")) != states
                ):
                    raise ValueError(f"States disagree with {manifest}: {snapshot}")
                members.append(
                    (
                        directory,
                        {
                            "id": f"{job.name}/{ident}",
                            "operation": kind,
                            "target": target,
                            "states": states,
                        },
                    )
                )
    if not members:
        raise ValueError(f"No scan combinations found in {jobs_dir}")
    return members


def plot_paths(directory):
    if (directory / "figure").is_symlink():
        return []
    return sorted(
        p
        for p in (directory / "figure").glob("*")
        if p.is_file() and not p.is_symlink() and p.suffix.lower() in (".png", ".jpg", ".jpeg", ".webp")
        and (p.stem.startswith(("m_", "Jpsi_"))
             or p.stem in {"legend", "dalitz_data_hist", "dalitz_fitted", "dalitz_pull"})
    )


def original_plot(path, label):
    mime = {".jpg": "jpeg", ".jpeg": "jpeg", ".png": "png", ".webp": "webp"}[
        path.suffix.lower()
    ]
    url = f"data:image/{mime};base64," + base64.b64encode(path.read_bytes()).decode(
        "ascii"
    )
    return [
        {"type": "text", "text": label},
        {"type": "image_url", "image_url": {"url": url, "detail": "high"}},
    ]


def fit_sources(pwa, directory, fit_ids):
    root = (pwa / directory).resolve()
    if root.parent != pwa.resolve() or root.name != directory or not re.fullmatch(r"(jobs|output)_\d+", directory):
        raise ValueError(f"Invalid numbered fit directory: {directory}")
    sources = {}
    for ident in fit_ids:
        folder = (pwa / ident).resolve()
        if (not folder.is_relative_to(root) or folder != pwa.resolve()/ident
                or not re.fullmatch(r"(?:jobs_\d+/job_phiss_(?:add|drop)/combo_\d+|output_\d+/model_\d+)", ident)):
            raise ValueError(f"Invalid fit ID for {directory}: {ident}")
        files = [
            folder / name
            for name in (
                "fit.log",
                "significance.json",
                "endpoints.json",
                "fit_frac.csv",
                "fit_frac_err.csv",
                "final_params.json",
                "error_matrix.npy",
                "error_matrix.txt",
            )
        ]
        for path in files + plot_paths(folder):
            if not path.is_symlink() and path.is_file() and path.resolve().is_relative_to(folder):
                sources[f"{ident}/{path.relative_to(folder).as_posix()}"] = path
    return sources


def evidence_index(pwa, fit_ids):
    """One allowlist for Teacher citations, Student retrieval and compact inventories."""
    sources, profiles, groups = {}, {}, {}
    for ident in fit_ids:
        products = fit_sources(pwa, ident.split("/", 1)[0], [ident])
        sources.update(products)
        suffixes = tuple(path[len(ident)+1:] for path in products)
        name = profiles.setdefault(suffixes, f"P{len(profiles)+1}")
        groups.setdefault(name, []).append(ident)
    return sources, {v: {"products": list(k), "fits": groups[v]} for k,v in profiles.items()}


def complete_scan(fits, baseline, catalog):
    """Check both baselines and every physical one-wave edit, including charged pairs."""
    for op in ("add", "drop"):
        expected = set()
        for group in ("kstp", "kk"):
            names = (
                baseline[group]
                if op == "drop"
                else set(catalog[group]) - set(baseline[group])
            )
            for name in names:
                states = {g: set(baseline[g]) for g in GROUPS}
                states[group].symmetric_difference_update([name])
                if group == "kstp":
                    states["kstm"].symmetric_difference_update([name[:-1] + "m"])
                expected.add(state_key(states))
        members = {
            k.rsplit("/", 1)[-1]: v for k, v in fits.items() if f"/job_phiss_{op}/" in k
        }
        base = members.pop("combo_0000", None)
        if (
            not base
            or base["operation"] != "baseline"
            or state_key(base["states"]) != state_key(baseline)
        ):
            return False
        actual = {
            state_key(v["states"]) for v in members.values() if v["operation"] == op
        }
        if actual != expected or len(members) != len(expected):
            return False
    return True


def fit_records(directory, names, previous, uncvg_thr):
    """Read all active fits and verify that the scan covers every logical wave exactly once."""
    members = scan_members(directory)
    records = {}
    for folder, member in members:
        ident = f"{directory.name}/{member['id']}"
        if ident in records:
            raise ValueError(f"Duplicate scan entry: {ident}")
        records[ident] = {
            **member,
            "model": model_ids(names, member["states"]),
            **read_fit_product(folder, uncvg_thr=uncvg_thr),
        }
    if not complete_scan(records, expand(names, previous), expand(names)):
        raise ValueError(f"Incomplete or inconsistent add/drop scan in {directory}")
    for ident, fit in records.items():
        if fit["operation"] == "baseline":
            continue
        baseline = records[ident.rsplit("/", 1)[0] + "/combo_0000"]
        (fit["edit"],) = difference(baseline["model"], fit["model"])
        if fit["success"] and baseline["success"]:
            fit["delta"] = {
                key: fit[key] - baseline[key]
                for key in ("nll", "aic", "free_parameters")
            }
    return records


def fit_summary(fit):
    keys = (
        "operation",
        "model",
        "outcome",
        "nll",
        "aic",
        "free_parameters",
        "edit",
        "delta",
        "significance",
    )
    stats = fit["random_starts"]
    fractions = fit.get("fractions") or {}
    cancellations = fractions.get("largest_cancellations") or []
    return {
        "covariance": fit.get("covariance"),
        "endpoints_available": fit.get("endpoints_available", False),
        "net_interference": fractions.get("interference_sum"),
        "largest_cancellation": cancellations[0] if cancellations else None,
        **{k: fit[k] for k in keys if k in fit},
        "convergence": {
            k: stats.get(k) for k in ("reported", "expected", "failed", "failed_fraction",
                                      "converged_nll_min_median_max", "near_best", "lower_failed")
        },
    }
