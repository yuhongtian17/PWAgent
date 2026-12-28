"""Resolve historical checks from immutable fits plus explicit reassessments."""
from pwagent.system.history import model_id, used
from pwagent.system.queueing import awaiting_baseline
from pwagent.teacher.teacher_api_validator import scan_decision


def scans(rounds, history, args):
    """Reapply the same rules after a new diagnosis or revised visual comparison."""
    results, overrides, changes = {}, {}, {}
    for row in rounds:
        overrides.update(row.get("teacher", {}).get("scan_rechecks", {}))
    for row in rounds:
        if row["kind"] != "scan":
            continue
        guide = row["teacher"]
        products = {i: history.fits[i] for i in guide["fits"]}
        baseline = [f for f in products.values() if f["operation"] == "baseline"]
        evidence = {i: overrides.get(i, item) for i, item in guide["effects"].items()}
        outcome = scan_decision({"effects": evidence}, products, args)
        for ident, decision in outcome["effects"].items():
            prior = products[ident].get("effect", guide["effects"][ident])
            if decision["effect"] != prior["effect"] or decision["reason"] != prior["reason"]:
                changes[ident] = {**decision, "revised_at": rounds[-1]["rd"],
                                  "control": overrides.get(ident, {}).get("control")}
        passed = (len(baseline) == 2 and all(f["single_check"] == "pass" for f in baseline)
                  and outcome["scan_supported"])
        results[row["directory"]] = {
            "model_id": model_id(row["models"][0]["model"]),
            "model": row["models"][0]["model"], "backend": row["backend"],
            "paired_with": row["selection"]["source"] if row["backend"] == "tf_pwa" else None,
            "passed": passed, "summary": guide["summary"],
            "baselines": {i: {"check": f["single_check"], "aic": f["aic"],
                               "diagnostics": f["diagnostics"], "summary": f["summary"]}
                          for i,f in products.items() if f["operation"] == "baseline"},
            "blockers": outcome["blockers"],
            "sigma_by_edit": {str(d["edit"]): [d["sigma"], d["effect"]] for d in outcome["effects"].values()},
            "counts": outcome["scan_counts"], "challenges": outcome["challenging_edits"],
            "pending": outcome["pending_review"],
        }
    return results, changes


def decide(rounds, guide, history, rank, args):
    stage = guide["analysis_stage"]
    limit = used(rounds, stage) >= getattr(args, stage + "_max_rd")
    guide["signal"] = "retry"

    def choose(signal, eligible, purpose):
        guide.update(signal=signal, choice=rank(eligible, purpose))

    if stage == "single_judge":
        verified = {i: f for i,f in history.fits.items() if f["backend"] == "tf_pwa"
                    and f["single_check"] == "pass"
                    and history.fits[f["paired_with"]]["single_check"] == "pass"}
        if verified:
            choose("verified", verified, "confirmed_single")
        elif eligible := history.eligible(stage):
            choose("selected", eligible, "verify_single")
        elif limit:
            candidates = history.eligible(stage, fallback=True)
            if not candidates:
                raise RuntimeError("No successful nonempty fit to advance at the single limit")
            choose("fallback", candidates, "single_limit")
        return

    results, guide["updated_effects"] = scans(rounds, history, args)
    guide["scan_status"] = results
    if rounds[-1]["kind"] == "scan":
        guide["scan_passed"] = results[rounds[-1]["directory"]]["passed"]
    fast = {i: s for i,s in results.items() if s["backend"] == "fast"}
    originals = {s["paired_with"]: s for s in results.values() if s["backend"] == "tf_pwa"}
    for ident, item in fast.items():
        if ident in originals:
            item["original"] = originals[ident]
    passed = {i: s for i,s in fast.items() if s["passed"] and
              (not args.verify_scan or originals.get(i, {}).get("passed"))}
    pending = {i: s for i,s in fast.items() if s["passed"] and i not in originals}
    if passed:
        choose("pass", passed, "confirmed_scan")
    elif pending and args.verify_scan:
        choose("verify_scan", pending, "verify_scan")
    elif awaiting_baseline(rounds) and history.unscanned():
        # Even the last proposal batch earns its promised full scan.
        guide["signal"] = "choose_baseline"
    elif limit or len(history.scanned) == (1 << len(guide["candidate_ids"]))-1:
        eligible = {i: s for i,s in fast.items()
                    if any(b["aic"] is not None for b in s["baselines"].values())}
        if not eligible:
            raise RuntimeError("No fitted scan baseline can be ranked for a best-effort result")
        choose("best_effort", eligible, "combine_limit")
