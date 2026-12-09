"""Read tf-pwa fit products and prepare labelled numerical and visual evidence."""

import base64
import csv
import io
import json
import math
import re
from collections import deque
from decimal import Decimal
from statistics import median

import numpy as np
import yaml


TRIAL = re.compile(r"^Fit (\d+)/(\d+): success=(True|False), NLL=(\S+)", re.I)
GROUPS = ("kstp", "kstm", "kk")
DEFAULT_CVG_THR = 0.2
NLL_TOLERANCE = Decimal("0.1")


def same_minimum(first, second):
    """Compare reported NLLs in decimal so a difference of exactly 0.1 is excluded."""
    return abs(Decimal(str(first)) - Decimal(str(second))) < NLL_TOLERANCE


def number(value):
    try:
        value = float(value)
    except (TypeError, ValueError, OverflowError):
        return None
    return value if math.isfinite(value) else None


def read_trials(directory, include_starts=False, cvg_thr=DEFAULT_CVG_THR):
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
    best = min(minima, default=None)
    summary = {
        "starts_at_best_nll": sum(same_minimum(v, best) for v in minima),
        "expected": total, "reported": len(trials), "converged": len(minima),
        "failed": failed, "failed_fraction": failed / total if not missing else None,
        "converged_nll_min_median_max": [min(minima), median(minima), max(minima)] if minima else [],
    }
    if cvg_thr > 0:
        # Missing outcomes bound the final failure fraction from below and above.
        if failed / total >= cvg_thr:
            status = "present"
        elif (failed + missing) / total < cvg_thr:
            status = "absent"
        else:
            status = "uncertain"
        summary["nonconvergence"] = status
    if include_starts:
        summary["starts"] = [{"index": i, "success": success, "nll": nll}
                             for i, (success, nll) in sorted(trials.items())]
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
    metrics = {"success": valid, "nll": nll, "free_parameters": k,
               "aic": 2 * (nll + k) if valid else None}
    if problem:
        metrics["result_error"] = problem
    return metrics


def classify_fit(metrics, trials, tail):
    if metrics["success"]:
        return "fitted"
    if trials["reported"] == trials["expected"] and trials["reported"]:
        if not trials["converged"]:
            return "nonconverged"
        if any("LinAlgError:" in line or "FloatingPointError:" in line for line in tail):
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


def fraction_summary(directory, compact):
    values = fraction_table(directory / "fit_frac.csv")
    if not values:
        return None
    errors = fraction_table(directory / "fit_frac_err.csv")
    components = [pair for pair in values if pair[0] == pair[1]]
    interference = [pair for pair in values if pair[0] != pair[1]]

    def entries(pairs):
        return [{"waves": list(pair), "fraction": values[pair], "error": errors.get(pair)}
                for pair in pairs]

    ranked = sorted(components, key=values.get, reverse=True)
    negative = sorted((p for p in interference if values[p] < 0), key=values.get)
    # A conservative review flag, in fractions of the total integrated intensity.
    # It cannot establish the shape of a component in a particular mass bin.
    flagged = [p for p in negative if -values[p] >= 0.5
               and -values[p] >= 0.5 * max(values.get((w, w), 0) for w in p)
               and (errors.get(p) is None or -values[p] >= 2 * abs(errors[p]))]
    return {
        "diagonal_sum": sum(values[p] for p in components),
        "interference_sum": sum(values[p] for p in interference),
        "components": entries(ranked[:4] if compact else ranked),
        "largest_cancellations": entries(negative[:3 if compact else 12]),
        "cancellation_flags": entries(flagged),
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
    info = {"dimension": len(diag), "minimum_eigenvalue": float(values[0]),
            "condition_number": number(np.linalg.cond(cov))}
    if (diag > 0).all() and len(diag) > 1:
        corr = np.abs(cov / np.sqrt(diag[:, None] * diag[None, :]))
        np.fill_diagonal(corr, 0)
        info["largest_absolute_parameter_correlation"] = float(corr.max())
    return info


def read_fit_product(directory, compact=False, cvg_thr=DEFAULT_CVG_THR):
    metrics = fit_metrics(directory)
    trials, tail = read_trials(directory, include_starts=not compact, cvg_thr=cvg_thr)
    try:
        covariance = covariance_summary(directory)
    except (ValueError, EOFError, np.linalg.LinAlgError) as exc:
        covariance = {"read_error": str(exc)}
    return {**metrics, "outcome": classify_fit(metrics, trials, tail), "random_starts": trials,
            "fractions": fraction_summary(directory, compact), "covariance": covariance, "log_tail": tail}


def state_edits(baseline, variant):
    edit = {}
    for op, source, other in (("add", variant, baseline), ("drop", baseline, variant)):
        changes = {g: [s for s in source[g] if s not in other[g]] for g in GROUPS}
        edit[op] = changes if any(changes.values()) else None
    return edit


def compare_fits(baseline, variant, baseline_states, variant_states):
    """Use the signed nested likelihood ratio, within the same data sample."""
    if not (baseline["success"] and variant["success"]):
        return {}
    comparison = {"delta_aic_variant_minus_baseline": variant["aic"] - baseline["aic"],
                  "delta_nll_variant_minus_baseline": variant["nll"] - baseline["nll"]}
    base = {(g, s) for g in GROUPS for s in baseline_states[g]}
    test = {(g, s) for g in GROUPS for s in variant_states[g]}
    if base < test:
        small, large = baseline, variant
    elif test < base:
        small, large = variant, baseline
    else:
        return comparison
    q = 2 * (small["nll"] - large["nll"])
    df = large["free_parameters"] - small["free_parameters"]
    comparison.update(nested_lr=q, delta_free_parameters=df)
    if q >= 0 and df > 0:
        from scipy.special import gammaincc, ndtri

        p = float(gammaincc(df / 2, q / 2))
        comparison.update(nominal_local_p=p, nominal_two_sided_z=number(-ndtri(p / 2)))
        if p == 0:
            comparison["p_underflow"] = True
    return comparison


def scan_members(jobs_dir, modes=("add", "drop")):
    """The scan manifests specify the active combinations, including both baselines."""
    members = []
    for mode in modes:
        job = jobs_dir / f"job_phiss_{mode}"
        if not job.is_dir():
            continue
        manifest = job / "combos.txt"
        pattern = r"(?:(?:add|drop)_)?combo_\d+" if mode == "review" else r"combo_\d+"
        if not manifest.is_file():
            # A transferred scan may contain the fitted snapshots alone.
            for folder in sorted(job.iterdir()):
                if not re.fullmatch(pattern, folder.name) or not (folder / "States.yaml").is_file():
                    continue
                states = yaml.safe_load((folder / "States.yaml").read_text(encoding="utf-8"))
                kind = "baseline" if folder.name == "combo_0000" else mode
                members.append((folder, {"id": f"{job.name}/{folder.name}", "operation": kind,
                                         "target": None, "states": states}))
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
                if snapshot.is_file() and yaml.safe_load(snapshot.read_text(encoding="utf-8")) != states:
                    raise ValueError(f"States disagree with {manifest}: {snapshot}")
                members.append((directory, {"id": f"{job.name}/{ident}", "operation": kind,
                                             "target": target, "states": states}))
    if not members:
        raise ValueError(f"No scan combinations found in {jobs_dir}")
    return members


def plot_paths(directory):
    return sorted(p for p in (directory / "figure").glob("*") if p.is_file()
                  and p.suffix.lower() in (".png", ".jpg", ".jpeg", ".webp"))


def mass_plot(name):
    return bool(re.search(r"(?:^|_)m_", name, re.I))


def original_plot(path, label):
    mime = {".jpg": "jpeg", ".jpeg": "jpeg", ".png": "png", ".webp": "webp"}[path.suffix.lower()]
    url = f"data:image/{mime};base64," + base64.b64encode(path.read_bytes()).decode("ascii")
    return [{"type": "text", "text": label},
            {"type": "image_url", "image_url": {"url": url, "detail": "high"}}]


def plot_messages(paths, source):
    """Tile plots per fit with labels; send actual JPEG pixels in the API request."""
    if not paths:
        return []
    from PIL import Image, ImageDraw, ImageOps

    paths = sorted(paths, key=lambda p: (0 if "m_" in p.stem else 1 if "dalitz" in p.stem.lower() else 2,
                                         p.name))
    cols, width, height = 2, 800, 560
    page_size = cols * cols
    parts = []
    for offset in range(0, len(paths), page_size):
        page = paths[offset:offset + page_size]
        sheet = Image.new("RGB", (min(cols, len(page)) * width,
                                  math.ceil(len(page) / cols) * (height + 22)), "white")
        draw = ImageDraw.Draw(sheet)
        for i, path in enumerate(page):
            x, y = (i % cols) * width, (i // cols) * (height + 22)
            with Image.open(path) as original:
                rgba = ImageOps.exif_transpose(original).convert("RGBA")
                rgba.thumbnail((width, height), Image.Resampling.LANCZOS)
                sheet.paste(rgba, (x + (width - rgba.width) // 2, y + 22), rgba)
            draw.text((x + 4, y + 3), f"{offset + i + 1}. {path.name}", fill="black")
        encoded = io.BytesIO()
        sheet.save(encoded, format="JPEG", quality=88)
        url = "data:image/jpeg;base64," + base64.b64encode(encoded.getvalue()).decode("ascii")
        caption = {"fit": source, "panels_in_reading_order": [p.name for p in page]}
        parts.extend(({"type": "text", "text": json.dumps(caption)},
                      {"type": "image_url", "image_url": {"url": url}}))
    return parts


def embedded_measurement(path):
    from PIL import Image

    with Image.open(path) as picture:
        value = picture.info.get("pwagent_projection")
        return json.loads(value) if value else None


def projection_inputs(directory, ident):
    images, measured = [], {}
    others = []
    for path in plot_paths(directory):
        if mass_plot(path.name) or path.stem.endswith("dalitz_pull"):
            key = f"{ident}/figure/{path.name}"
            images.extend(original_plot(path, key))
            value = embedded_measurement(path)
            if value is not None:
                measured[key] = value
        else:
            others.append(path)
    images.extend(plot_messages(others, ident))
    return images, measured


def scan_evidence(directory, cvg_thr, include_review=False):
    records = {}
    modes = ("add", "drop", "review") if include_review else ("add", "drop")
    for folder, member in scan_members(directory, modes):
        ident = f"{directory.name}/{member['id']}"
        records[ident] = {**member, **read_fit_product(folder, compact=True, cvg_thr=cvg_thr),
                          "id": ident, "plots": [p.name for p in plot_paths(folder)]}
    for ident, item in records.items():
        if item["operation"] != "baseline":
            base_id = ident.rsplit("/", 1)[0] + "/combo_0000"
            item["baseline_id"] = base_id
            base = records.get(base_id)
            item["comparison"] = compare_fits(base, item, base["states"], item["states"]) if base else {}
    if not any(r["success"] or r["random_starts"]["reported"] for r in records.values()):
        raise ValueError(f"No fitted results or completed starts in {directory}")
    return records
