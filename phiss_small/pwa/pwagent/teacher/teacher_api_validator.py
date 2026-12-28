"""Require localized diagnoses, explicit conflicts and traceable paired judgments."""

from math import isfinite
from warnings import warn

from pwagent.system.history import model_id
from pwagent.system.repair import Checks
from pwagent.system.utils import apply_edits


DIAGNOSTICS = ("overfitting", "underfitting", "pathological_interference", "nonconvergence")
LABELS = ("absent", "present", "uncertain")


def boolean(answer, name):
    value = answer.get(name)
    if type(value) is not bool:
        raise ValueError(f"{name} must be a boolean")
    return value


def label(value, choices, name):
    if value not in choices:
        raise ValueError(f"{name} must be one of {choices}")
    return value


def explanation(answer, name):
    value = answer.get(name) if isinstance(answer, dict) else None
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"Provide a nonempty explanation in {name}")
    return value.strip()


def conflict(item, name):
    if not isinstance(item, dict):
        raise ValueError(f"{name}: uncertain requires explicit for and against evidence")
    yes, no = (explanation(item, k) for k in ("for", "against"))
    if yes.casefold() == no.casefold():
        raise ValueError(f"{name}: opposing evidence must differ")
    return {"for": yes, "against": no}


def evidence_for(diag, answer, model, names):
    supplied = answer.get("evidence")
    if not isinstance(supplied, dict):
        raise ValueError("evidence must be an object, use {} when all are absent")
    evidence = {}
    for name, value in diag.items():
        if value == "absent" or name == "nonconvergence" and value != "uncertain":
            continue
        item = supplied.get(name)
        if value == "uncertain":
            evidence[name] = conflict(item, name)
            continue
        if not isinstance(item, dict):
            raise ValueError(f"{name} present requires specific evidence in evidence.{name}")
        reason = explanation(item, "reason")
        if name == "pathological_interference":
            waves = item.get("waves")
            if (not isinstance(waves, list) or len(waves) < 2
                    or any(type(i) is not int or i not in model for i in waves)):
                raise ValueError(f"{name}: identify the interfering fitted waves with candidate IDs")
            for wave in set(waves):
                max_members = 2 if names and names[wave-1].endswith("p/m") else 1
                if waves.count(wave) > max_members:
                    raise ValueError(f"{name}: repeated wave {wave} is not a distinct component")
            evidence[name] = {"waves": waves, "reason": reason}
        else:
            channel = label(item.get("channel"), ("kk", "kstp", "kstm"), name + ".channel")
            limits = item.get("range_GeV")
            if (not isinstance(limits, list) or len(limits) != 2
                    or not all(type(x) in (float, int) and isfinite(x) for x in limits)
                    or not 0 <= limits[0] < limits[1]):
                raise ValueError(f"{name}: give a physical ordered mass interval [low, high] in range_GeV")
            evidence[name] = {"channel": channel, "range_GeV": limits, "reason": reason}
    return evidence


def validate_fit(answer, fit, uncvg_thr, previous=None, names=None):
    checks = Checks()
    broad = checks.check("broad_agreement", boolean, answer, "broad_agreement")
    summary = checks.check("summary", explanation, answer, "summary")
    supplied = answer.get("diagnostics")
    flags, proof, changes = {}, {}, {}
    if not isinstance(answer.get("evidence"), dict):
        # Missing evidence entries are validated only where a diagnosis requires them.
        answer["evidence"] = {}
    for name in DIAGNOSTICS:
        value = supplied.get(name) if isinstance(supplied, dict) else None
        if isinstance(value, dict):
            labels = {v for k,v in value.items() if k in ("status","label","verdict") and v in LABELS}
            if len(labels) == 1:
                warn(f"Unwrapped diagnostics.{name}")
                if isinstance(value.get("evidence"),dict):
                    answer["evidence"].setdefault(name, value["evidence"])
                value = labels.pop()
        if name == "nonconvergence" and uncvg_thr > 0:
            value = fit["random_starts"]["nonconvergence"]
        flag = checks.check(("diagnostics", name), label, value, LABELS, name)
        if flag:
            flags[name] = flag
            if flag != "absent" and (name != "nonconvergence" or flag == "uncertain"):
                item = checks.check(("evidence", name), evidence_for, {name: flag}, answer,
                                    fit["model"], names)
                if item:
                    proof.update(item)
    if previous is not None:
        prior = {**previous["diagnostics"], "broad_agreement": previous["broad_agreement"]}
        for name, value in {**flags, "broad_agreement": broad}.items():
            if value is not None and value != prior[name]:
                changes[name] = checks.check(("changes", name), explanation, answer.get("changes"), name)
    checks.finish()
    status = "pass"
    if not fit["success"] or not broad or "present" in flags.values():
        status = "fail"
    elif "uncertain" in flags.values():
        status = "uncertain"
    return {"single_check": status, "broad_agreement": broad, "diagnostics": flags,
            "evidence": proof, "changes": changes, "summary": summary}


def history_screen(answer, historical, controls):
    """Each prior attempt must receive exactly one screening decision."""
    checks = Checks()
    summary = checks.check("summary", explanation, answer, "summary")
    reopen = answer.get("reopen")
    if not isinstance(reopen, dict):
        checks.error("reopen", "Provide an object of exceptions, or {} to keep all.")
        reopen = {}
    requests = {}
    for ident, entry in reopen.items():
        if ident not in historical or historical[ident]["outcome"] != "fitted":
            warn(f"Ignored unknown or unfitted historical target {ident}")
            continue
        links = entry.get("compared_with") if isinstance(entry, dict) else None
        if (not isinstance(links, list) or not links
                or not all(isinstance(j, str) and j in controls and j != ident for j in links)
                or len(set(links)) != len(links)):
            checks.error(("reopen", ident), "compared_with needs distinct IDs from new_fits or requested_controls")
        elif not set(links).difference(historical[ident]["previous_controls"]):
            warn(f"No fresh control for {ident}. Keeping existing judgment.")
        else:
            reason = checks.check(("reopen", ident, "reason"), explanation, entry, "reason")
            requests[ident] = {"compared_with": links, "reason": reason}
    checks.finish()
    return {"summary": summary, "keep": [i for i in historical if i not in requests], "reopen": requests}


def suggestions(answer, sources, history, names):
    items = answer.get("suggestions")
    if not isinstance(items, list):
        raise ValueError("suggestions must be an array")
    result = []
    for i, item in enumerate(items, 1):
        if not isinstance(item, dict):
            raise ValueError(f"suggestion {i} must be an object")
        base = history.resolve_fit(item.get("base"))
        files = item.get("files")
        if not isinstance(files, list) or not all(isinstance(f, str) for f in files):
            raise ValueError(f"suggestion {i}: files must be an array of product paths")
        files = [f if f in sources else base + "/" + f for f in files]
        missing = [f for f in files if f not in sources]
        if missing:
            warn(f"Unavailable derived products {missing}. Retaining suggestion with available evidence.")
            files = [f for f in files if f in sources]
        target = apply_edits(item.get("edit"), history.fits[base]["model"], names)
        if len(target["edit"]) != len(item["edit"]):
            raise ValueError("Use only distinct valid changes relative to base")
        mid = model_id(target["model"])
        prior = history.by_model.get(mid, [])
        action = label(item.get("action"), ("fit", "compare"), "action")
        if action == "compare" and not prior:
            raise ValueError(f"suggestion {i}: there is no fitted target to compare. Use fit.")
        if action == "fit" and history.count(target["model"]) > 1:
            warn(f"suggestion {i}: two Student selections exhausted. Compare archived evidence.")
            action = "compare"
        result.append({"action": action, "base": base, "base_model_id": model_id(history.fits[base]["model"]),
                       **target, "model_id": mid, "prior_ids": list(prior),
                       "student_count": history.count(target["model"]),
                       "reason": explanation(item, "reason"), "files": list(dict.fromkeys(files))})
    return result


def advice(answer, sources, history, names, post, prior_effects, fits):
    checks = Checks()
    summary = checks.check("summary", explanation, answer, "summary")
    items = answer.get("suggestions")
    accepted, updates = [], {}
    if not isinstance(items, list):
        checks.error("suggestions", "Expected an array of suggestions or []")
        items = []
    for i, raw in enumerate(items):
        item = checks.check(("suggestions", i), suggestions, {"suggestions": [raw]}, sources, history, names)
        if not item:
            continue
        if post and (item[0]["action"] != "compare" or item[0]["edit"]):
            checks.error(("suggestions", i), "Baseline advice must compare existing fits with edit=[]")
        accepted.extend(item)
    raw = answer.get("scan_rechecks", {})
    if not isinstance(raw, dict):
        checks.error("scan_rechecks", "Expected a dictionary or {}")
        raw = {}
    for ident, check in raw.items():
        slot = ("scan_rechecks", ident)
        if ident not in prior_effects:
            warn(f"Ignored recheck outside prior_visual_conflicts: {ident}")
            continue
        control = check.get("control") if isinstance(check, dict) else None
        if (not isinstance(control, str) or control not in fits
                or fits[control].get("outcome") != "fitted"):
            checks.error(slot, "Use a successful current fit ID as control")
            continue
        updates[ident] = {"control": control,
                          "clear_improvement": checks.check(slot+("clear_improvement",), boolean, check, "clear_improvement"),
                          "reason": checks.check(slot+("reason",), explanation, check, "reason")}
    checks.finish()
    return {"summary": summary, "suggestions": accepted, "scan_rechecks": updates}


def classify_effect(operation, sigma, threshold, nonconvergence, improvement):
    if sigma is None:
        return "pending_review"
    high = sigma > threshold
    # Only the two branches that would challenge the baseline depend on convergence.
    if high == (operation == "add"):
        if nonconvergence != "absent":
            return "uncertain"
    elif improvement:
        return "uncertain"
    return "significant" if high else "not_significant"


def scan_decision(answer, fits, args, paired=None):
    raw = answer.get("effects")
    variants = {i: f for i, f in fits.items() if f["operation"] != "baseline"}
    checks = Checks()
    if not isinstance(raw, dict):
        checks.error("effects", "Give an object keyed by all variant IDs")
        checks.finish()
    for ident in set(raw) - set(variants):
        warn(f"Ignored non-variant effect {ident}")
    decisions, challenges, pending = {}, [], []
    counts = {}
    for op in ("drop", "add"):
        threshold = getattr(args, f"sigma_{op}_thr")
        limit = getattr(args, f"unctn_{op}_thr")
        tally = dict.fromkeys(("significant", "not_significant", "uncertain", "pending_review"), 0)
        for ident, fit in variants.items():
            if fit["operation"] != op:
                continue
            item = raw.get(ident)
            slot = ("effects", ident)
            if not isinstance(item, dict):
                checks.error(slot, "Supply clear_improvement (boolean) and reason (text)")
                continue
            improved = checks.check(slot+("clear_improvement",), boolean, item, "clear_improvement")
            reason = checks.check(slot+("reason",), explanation, item, "reason")
            if improved is None:
                continue
            sigma = fit["significance"]["sigma"]
            effect = classify_effect(op, sigma, threshold, fit["diagnostics"]["nonconvergence"], improved)
            if effect == "uncertain":
                direction = ("compare" if (sigma > threshold) == (op == "drop")
                             else "retain" if op == "drop" else "exclude")
            elif op == "drop":
                direction = "retain" if effect == "significant" else "remove"
            else:
                direction = "add" if effect == "significant" else "exclude"
            entry = {"operation": op, "preference": direction, "edit": fit["edit"], "sigma": sigma, "threshold": threshold,
                     "clear_improvement": improved, "reason": reason,
                     "effect": effect}
            if paired and effect != paired[ident]["effect"]:
                entry["change_reason"] = checks.check(slot+("change_reason",), explanation, item, "change_reason")
            decisions[ident] = entry
            tally[effect] += 1
            if effect == "pending_review":
                pending.append(ident)
            if effect == ("not_significant" if op == "drop" else "significant"):
                challenges.append(fit["edit"])
        total = sum(tally.values())
        fraction = tally["uncertain"] / total if total else 0.
        bad = tally["not_significant" if op == "drop" else "significant"]
        counts[op] = {**tally, "total": total, "uncertain_fraction": fraction, "limit": limit,
                      "passed": not total or (not bad and not tally["pending_review"] and fraction < limit)}
    checks.finish()
    blockers = {"baseline_single": [i for i,f in fits.items() if f["operation"] == "baseline"
                                     and f["single_check"] != "pass"],
                "weak_drops": [e for e in challenges if e < 0],
                "strong_adds": [e for e in challenges if e > 0], "pending": pending,
                "uncertain_limit": [op for op,g in counts.items() if g["total"]
                                    and g["uncertain_fraction"] >= g["limit"]]}
    return {"blockers": blockers, "effects": decisions, "challenging_edits": challenges, "pending_review": pending,
            "scan_counts": counts, "scan_supported": all(g["passed"] for g in counts.values())}


def ranking(answer, eligible):
    checks = Checks()
    ident = answer.get("source")
    if not isinstance(ident, str) or ident not in eligible:
        checks.error("source", f"{ident!r} is not an eligible verification or ranking source. "
                     "Copy the exact fit or scan ID from eligible.", choices=list(eligible))
    reason = checks.check("rationale", explanation, answer, "rationale")
    checks.finish()
    return {"source": ident, "model_id": model_id(eligible[ident]["model"]),
            "model": eligible[ident]["model"], "rationale": reason}
