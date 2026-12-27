"""One Student ballot over distinct fitted sets. The list travels with the scan plan."""
from collections import defaultdict

from pwagent.system.history import key, used


def remaining(rounds, maximum):
    return max(0, maximum - used(rounds, "combine_judge") + 1)


def pool(history):
    return {i: history.fits[i] for i in history.representatives()
            if history.fits[i].get("outcome") == "fitted"
            and history.fits[i].get("aic") is not None
            and key(history.fits[i]["model"]) not in history.scanned}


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
            probes[key(this["model"])].append([-wave if drop else wave, sigma, signal, ident])

    controls = history.scan_guidance()
    result = {}
    for source, f in eligible.items():
        model = set(f["model"])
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
        result[source] = {
            "model": f["model"], "check": f["single_check"],
            "probes": probes[key(model)],
            "closest_scan": [closest[2], closest[3], closest[4]] if closest else None,
            "metrics": [f["nll"], f["free_parameters"], f["aic"], trials.get("failed"),
                        trials.get("near_best"), f.get("net_interference")],
        }
    def order(i):
        item = result[i]
        return (item["check"] != "pass",
                any(p[2] == "conflict" for p in item["probes"]),
                len(item["closest_scan"][2]) if item["closest_scan"] else 0,
                -len(item["closest_scan"][1]) if item["closest_scan"] else 0,
                item["metrics"][2])
    return {i:result[i] for i in sorted(result, key=order)}


def previous(history, eligible):
    sources = {key(f["model"]): i for i,f in eligible.items()}
    return [{**item, "source": sources[key(item["model"])]}
            for item in history.pending_baselines if key(item["model"]) in sources]


def materialize(history, eligible, priority):
    """Keep the Student order. Derive changes locally by wave set, then pop once."""
    old = {key(item["model"]): n for n,item in enumerate(previous(history, eligible), 1)}
    ranked = [{"source": item["source"], "model": eligible[item["source"]]["model"],
               "reason": item["reason"]} for item in priority]
    new = {key(item["model"]): n for n,item in enumerate(ranked, 1)}
    changes = {m: [old.get(m), new.get(m)] for m in sorted(old.keys() | new.keys())
               if old.get(m) != new.get(m)}
    head = ranked[0]
    return {"priority": ranked, "remaining": ranked[1:], "changes": changes,
            "source": head["source"], "models": [{"model": head["model"], "edit": []}]}
