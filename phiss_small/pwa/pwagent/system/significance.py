"""Directional, local likelihood-ratio comparisons in TF-PWA's two-sided convention."""
import argparse
import json
import math
import re
import sys
from functools import lru_cache
from pathlib import Path

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from pwagent.system.json_writer import write_json


@lru_cache(None)
def reference(root):
    if root is not None:
        sys.path.insert(0, str(root))
    try:
        from tf_pwa.significance import significance
        return significance
    finally:
        if root is not None:
            sys.path.pop(0)


def _sigma(q, df, backend, root):
    from scipy.stats import chi2, norm
    if backend == "tf_pwa":
        z = reference(root)(q / 2, 0., df)
    elif backend == "fast":
        z = norm.isf(chi2.sf(q, df) / 2)
    else:
        raise ValueError(f"Unknown backend {backend}")
    if math.isfinite(z):
        return float(z)
    # Extreme tails can underflow even in chi2.logsf. Integrate the upper
    # incomplete gamma tail in log space via its large-x asymptotic series.
    from scipy.special import ndtri_exp
    x, a = q / 2, df / 2
    term = total = 1.
    for i in range(1, 10000):
        term *= (a-i) / x
        total += term
        if abs(term) <= 1e-16 * total:
            logp = (a-1)*math.log(x) - x - math.lgamma(a) + math.log(total)
            return float(-ndtri_exp(logp - math.log(2)))
    return None


def compare(base, variant, operation, backend, root=None):
    """Only nested, successful fits with more parameters in the larger model."""
    result = dict(backend=backend, operation=operation, delta_nll=None,
                  delta_ndf=None, sigma=None, reason=None)
    if operation not in ("drop", "add"):
        raise ValueError("Expected a one-state add or drop")
    less, more = (base, variant) if operation == "add" else (variant, base)
    for fit in (less, more):
        if (not fit.get("success", fit.get("outcome") == "fitted")
                or fit.get("nll") is None or not math.isfinite(fit["nll"])
                or type(fit.get("free_parameters")) is not int or fit["free_parameters"] < 0):
            return {**result, "reason": "missing_or_failed_fit"}
    diff = less["nll"] - more["nll"]
    df = more["free_parameters"] - less["free_parameters"]
    if not math.isfinite(2*diff):
        return {**result, "reason": "nonfinite_difference"}
    result.update(delta_nll=diff, delta_ndf=df)
    if df <= 0:
        return {**result, "reason": "nonpositive_delta_ndf"}
    if diff < 0:
        return {**result, "reason": "reversed_nll"}
    sigma = _sigma(2*diff, df, backend, root)
    if sigma is None or not math.isfinite(sigma):
        return {**result, "reason": "unresolved_tail"}
    return {**result, "sigma": sigma}


def log_result(directory, target, result):
    from pwagent.teacher.teacher_utils import read_trials
    stats, _ = read_trials(directory)
    cvg = f"{stats['converged']}/{stats['expected']}" if stats["reported"] else "n/a"
    result["cvg"] = cvg
    sigma = result["sigma"]
    value = f"{sigma:.10g}σ" if sigma is not None else f"pending_review ({result['reason']})"
    line = (f"[significance] {result['backend']} {result['operation']} {target} "
            f"delta_NLL={result['delta_nll']} delta_Ndf={result['delta_ndf']} sigma={value} cvg={cvg}")
    print(f"{directory.name} {line}", flush=True)
    log = directory / "fit.log"
    # Replaying a completed batch must not accumulate stale comparisons.
    if log.is_file():
        with log.open("rb+") as out:
            out.seek(max(0, log.stat().st_size - 4096))
            tail = out.read()
            start = tail.rfind(b"\n[significance] ")
            if start >= 0 and tail[start+1:].count(b"\n") == 1:
                out.seek(start-len(tail), 2)
                out.truncate()
    with log.open("a", encoding="utf-8") as out:
        print("\n" + line, file=out)
    write_json(directory/"significance.json", {"target": target, **result})


def report(job, backend, root):
    from pwagent.teacher.teacher_utils import fit_metrics
    mode = job.name.rsplit("_", 1)[1]
    base = fit_metrics(job/"combo_0000")
    from pwagent.teacher.teacher_utils import read_trials
    stats, _ = read_trials(job/"combo_0000")
    cvg = f"{stats['converged']}/{stats['expected']}" if stats["reported"] else "n/a"
    print(f"combo_0000 [baseline] {backend} {mode} NLL={base['nll']} "
          f"Ndf={base['free_parameters']} cvg={cvg}", flush=True)
    results = {}
    for line in (job/"combos.txt").read_text(encoding="utf-8").splitlines():
        if not line.strip() or line.startswith("#"):
            continue
        ident, kind, target, states = line.split("\t", 3)
        if kind == "baseline" and ident == "combo_0000":
            continue
        if not re.fullmatch("combo_[0-9]+", ident) or kind != mode or ident in results:
            raise ValueError(f"Invalid variant {ident} in {job}")
        folder = job/ident
        result = compare(base, fit_metrics(folder), mode, backend, root)
        if not any(json.loads(states).values()):
            result.update(sigma=None, reason="empty_amplitude")
        log_result(folder, target, result)
        results[ident] = {"target": target, **result}
    write_json(job/"significance.json", results)
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--jobs-root", type=Path, required=True)
    parser.add_argument("--channel", required=True)
    parser.add_argument("--backend", choices=["tf_pwa", "fast"], required=True)
    parser.add_argument("--tf-pwa-root", type=Path, required=True)
    args = parser.parse_args()
    for mode in ("add", "drop"):
        report(args.jobs_root/f"job_{args.channel}_{mode}", args.backend, args.tf_pwa_root)
