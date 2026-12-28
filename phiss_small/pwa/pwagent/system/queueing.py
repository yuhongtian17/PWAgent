"""One Student ballot over distinct fitted sets. The list travels with the scan plan."""
from collections import defaultdict

from pwagent.system.history import is_proposal, used


def awaiting_baseline(rounds):
    """An optional original verification can intervene between proposals and ranking."""
    for row in reversed(rounds):
        if row["analysis_stage"] == "combine_judge" and row["backend"] == "fast":
            return is_proposal(row)
    return False


def remaining(rounds, maximum):
    return max(0, maximum - max(0, used(rounds, "combine_judge") - 1))


def profile(history, eligible, args):
    """Summarize observed nested comparisons from the candidate's own perspective."""
    probes = defaultdict(list)
    for ident, f in history.fits.items():
        result = f.get("significance", {})
        sigma = result.get("sigma")
        base = result.get("base")
        if f["operation"] in ("add", "drop"):
            base = ident.rsplit("/", 1)[0] + "/combo_0000"
        if base not in history.fits or not f["model"]:
            continue
        prior = history.fits[base]
        diff = set(prior["model"]) ^ set(f["model"])
        if len(diff) != 1 or prior["backend"] != f["backend"]:
            continue
        wave = diff.pop()
        # For a scan variant the existing measurement is the inverse edit.
        for this, other in ((f,prior), (prior,f)):
            drop = wave in this["model"]
            threshold = args.sigma_drop_thr if drop else args.sigma_add_thr
            signal = "pending" if sigma is None else (
                "supports" if (sigma > threshold) == drop else
                "conflict" if other["diagnostics"]["nonconvergence"] == "absent" else "uncertain")
            probes[this["model_id"]].append([-wave if drop else wave, sigma, signal, ident])

    controls = history.scan_guidance()
    result = {}
    for mid, record in eligible.items():
        f = history.fits[record["reference_fit_id"]]
        model = set(record["model"])
        trials = f.get("convergence", {})
        nearby = []
        for scan in controls:
            prefs = scan["preferences"]
            target = set(scan["joint_test"] or scan["model"])
            # Neutralize edits whose preferred direction is explicitly undecided.
            undecided = {w for w,_ in prefs.get("compare", [])}
            mismatch = sorted((target ^ model) - undecided)
            fixed = sorted((set(scan["model"]) ^ target) - set(mismatch))
            nearby.append((len(mismatch), -len(fixed), scan["scan"], fixed, mismatch))
        closest = min(nearby, default=None)
        result[mid] = {
            "model": record["model"], "check": record["single_check"],
            "reference_fit_id": record["reference_fit_id"],
            "fit_ids": record["fit_ids"], "probes": probes[mid],
            "closest_scan": [closest[2], closest[3], closest[4]] if closest else None,
            "metrics": [f.get("nll"), f.get("free_parameters"), f["aic"], trials.get("failed"),
                        trials.get("near_best"), f.get("net_interference")],
        }
        if len(record["fit_ids"]) > 1:
            result[mid]["other_fits"] = {
                i: [h["backend"], h["operation"], h["single_check"], h.get("aic"),
                    h.get("convergence", {}).get("failed"), h.get("convergence", {}).get("near_best")]
                for i in record["fit_ids"] if i != record["reference_fit_id"]
                for h in [history.fits[i]]}

    def order(i):
        item = result[i]
        return (item["check"] != "pass",
                any(p[2] == "conflict" for p in item["probes"]),
                len(item["closest_scan"][2]) if item["closest_scan"] else 0,
                -len(item["closest_scan"][1]) if item["closest_scan"] else 0,
                item["metrics"][2])
    return {i:result[i] for i in sorted(result, key=order)}


def previous(history, eligible):
    return [item for item in history.pending_baselines if item["model_id"] in eligible]


def materialize(history, eligible, priority):
    """Only the head needs a concrete fit reference. The tail survives new attempts."""
    old = {item["model_id"]: n for n,item in enumerate(history.pending_baselines, 1)}
    new = {item["model_id"]: n for n,item in enumerate(priority, 1)}
    changes = {m: [old.get(m), new.get(m)] for m in sorted(old.keys() | new.keys())
               if old.get(m) != new.get(m)}
    if not new or len(new) != len(priority) or not new.keys() <= eligible.keys():
        raise ValueError("Priority must contain distinct eligible model IDs")
    mid = priority[0]["model_id"]
    record = eligible[mid]
    return {"priority": priority, "remaining": priority[1:], "changes": changes,
            "model_id": mid, "reference_fit_id": record["reference_fit_id"],
            "models": [{"model_id": mid, "model": record["model"], "edit": []}]}
