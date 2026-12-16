"""Require localized diagnoses, explicit conflicts and traceable paired judgments."""

from math import isfinite
from warnings import warn

from pwagent.system.history import key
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


def validate_fit(answer, fit, cvg_thr, previous=None, names=None):
    broad = boolean(answer, "broad_agreement")
    supplied = answer.get("diagnostics")
    if not isinstance(supplied, dict):
        raise ValueError("diagnostics must be an object")
    flags = {name: label(supplied.get(name), LABELS, name) for name in DIAGNOSTICS}
    if cvg_thr > 0:
        flags["nonconvergence"] = fit["random_starts"]["nonconvergence"]
    proof = evidence_for(flags, answer, fit["model"], names)
    changes = {}
    if previous is not None:
        prior = {**previous["diagnostics"], "broad_agreement": previous["broad_agreement"]}
        for name, value in {**flags, "broad_agreement": broad}.items():
            if value != prior[name]:
                raw = answer.get("changes")
                if not isinstance(raw, dict) or name not in raw:
                    raise ValueError(f"Explain changed {name} from {prior[name]} to {value} in changes.{name}")
                changes[name] = explanation(raw, name)
    status = "pass"
    if not fit["success"] or not broad or "present" in flags.values():
        status = "fail"
    elif "uncertain" in flags.values():
        status = "uncertain"
    return {"single_check": status, "broad_agreement": broad, "diagnostics": flags,
            "evidence": proof, "changes": changes, "summary": explanation(answer, "summary")}


def suggestions(answer, sources, history, names):
    items = answer.get("suggestions")
    if not isinstance(items, list):
        raise ValueError("suggestions must be an array")
    result = []
    for i, item in enumerate(items, 1):
        if not isinstance(item, dict):
            raise ValueError(f"suggestion {i} must be an object")
        base = item.get("base")
        if not isinstance(base, str) or not history.fits.get(base, {}).get("model"):
            raise ValueError(f"suggestion {i} needs an exact nonempty base fit ID")
        files = item.get("files")
        if not isinstance(files, list) or any(not isinstance(f, str) or f not in sources for f in files):
            raise ValueError(f"suggestion {i}: cite only available_files, or use []")
        target = apply_edits(item.get("edit"), history.fits[base]["model"], names)
        prior = history.ids.get(key(target["model"]), [])
        action = label(item.get("action"), ("fit", "compare"), "action")
        if action == "compare" and not prior:
            raise ValueError(f"suggestion {i}: there is no fitted target to compare. Use fit.")
        if action == "fit" and len(prior) > 1:
            warn(f"suggestion {i}: target already fitted {len(prior)} times. Compare archived evidence.")
            action = "compare"
        result.append({"action": action, "base": base, **target, "prior_ids": prior,
                       "reason": explanation(item, "reason"), "files": list(dict.fromkeys(files))})
    return result


def scan_decision(answer, fits, states_thr, paired=None):
    effects = answer.get("effects")
    variants = {k: v for k, v in fits.items() if v["operation"] != "baseline"}
    if not variants or not isinstance(effects, dict) or set(effects) != set(variants):
        raise ValueError("effects must cover exactly the non-baseline fit IDs")
    decisions, challenges = {}, []
    uncertain = 0
    for ident, fit in variants.items():
        item = effects[ident]
        if not isinstance(item, dict):
            raise ValueError(f"Invalid effect for {ident}")
        effect = label(item.get("effect"), ("significant", "not_significant", "uncertain"), ident)
        drop = fit["operation"] == "drop"
        entry = {"edit": fit["edit"], "reason": explanation(item, "reason")}
        if fit["single_check"] == "fail":
            fixed = "significant" if drop else "not_significant"
            if effect != fixed:
                warn(f"{ident}: failed variant overrides {effect} with {fixed}")
                entry["override"] = "failed_variant"
            effect = fixed
        elif effect == "uncertain":
            entry["conflict"] = conflict(item.get("conflict"), ident)
        entry["effect"] = effect
        if paired and effect != paired[ident]["effect"]:
            entry["change_reason"] = explanation(item, "change_reason")
        decisions[ident] = entry
        if effect == "uncertain":
            uncertain += 1
        elif effect == ("not_significant" if drop else "significant"):
            challenges.append(fit["edit"])
    total = len(decisions)
    subjective = boolean(answer, "uncertain_is_minority")
    minority = uncertain / total < states_thr if states_thr > 0 else subjective
    return {"effects": decisions, "challenging_edits": challenges, "uncertain_count": uncertain,
            "state_count": total, "uncertain_is_minority": minority,
            "scan_supported": minority and not challenges}


def ranking(answer, eligible):
    ident = answer.get("source")
    if not isinstance(ident, str) or ident not in eligible:
        raise ValueError("source must be one exact key of eligible: " + repr(list(eligible)))
    return {"source": ident, "model": eligible[ident]["model"],
            "rationale": explanation(answer, "rationale")}
