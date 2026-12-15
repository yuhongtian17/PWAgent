"""Validate Teacher replies and derive decisions from the verified evidence."""

from warnings import warn

from pwagent.system.utils import valid_edits


def boolean(answer, key):
    value = answer.get(key)
    if type(value) is not bool:
        raise ValueError(f"{key} must be a boolean")
    return value


def label(value, choices, key):
    if value not in choices:
        raise ValueError(f"{key} must be one of {choices}")
    return value


def explanation(answer, key):
    value = answer.get(key)
    if isinstance(value, str) and value.strip():
        return value.strip()
    warn(f"Missing explanation: {key}", stacklevel=2)
    return ""


def validate_fit(answer, fit, cvg_thr):
    broad = boolean(answer, "broad_agreement")
    supplied = answer.get("diagnostics")
    if not isinstance(supplied, dict):
        raise ValueError("diagnostics must be an object")
    flags = {}
    for key in (
        "overfitting",
        "underfitting",
        "pathological_interference",
        "nonconvergence",
    ):
        value = (
            fit["random_starts"]["nonconvergence"]
            if key == "nonconvergence" and cvg_thr > 0
            else supplied.get(key)
        )
        flags[key] = label(value, ("absent", "present", "uncertain"), key)
    status = "pass"
    if not fit["success"] or not broad or "present" in flags.values():
        status = "fail"
    elif "uncertain" in flags.values():
        status = "uncertain"
    return {
        "single_check": status,
        "broad_agreement": broad,
        "diagnostics": flags,
        "summary": explanation(answer, "summary"),
    }


def suggestions(answer, sources, bases, names):
    items = answer.get("suggestions")
    if not isinstance(items, list):
        warn("Missing itemized suggestions", stacklevel=2)
        return []
    effective = []
    for item in items:
        if not isinstance(item, dict):
            warn("Skipping a malformed suggestion", stacklevel=2)
            continue
        files = item.get("files")
        if not isinstance(files, list):
            warn("Missing suggested files", stacklevel=2)
            files = []
        files = list(dict.fromkeys(f for f in files if isinstance(f, str)))
        for f in files:
            if f not in sources:
                warn(f"Suggested fit product unavailable: {f}", stacklevel=2)
        edits = item.get("edit")
        if not isinstance(edits, list):
            warn("Missing or malformed suggested edit", stacklevel=2)
            edits = []
        # Keep an edit if it is applicable to at least one of the bases.
        removable = {i for base in bases for i in base}
        common = set.intersection(*(set(base) for base in bases))
        previous = common | {-e for e in edits if type(e) is int and e < 0 and -e in removable}
        effective.append(
            {
                "reason": explanation(item, "reason"),
                "files": files,
                "edit": valid_edits(edits, previous, names),
            }
        )
    return effective


def scan_decision(answer, fits, states_thr):
    effects = answer.get("effects")
    if not isinstance(effects, dict):
        raise ValueError("effects must cover all scanned variants")
    decisions, required = {}, []
    uncertain = 0
    for ident, fit in fits.items():
        if fit["operation"] == "baseline":
            continue
        item = effects.get(ident)
        if not isinstance(item, dict):
            raise ValueError(f"Missing effect for {ident}")
        effect = label(
            item.get("effect"), ("significant", "not_significant", "uncertain"), ident
        )
        drop = fit["operation"] == "drop"
        if fit["single_check"] == "fail":
            effective = "significant" if drop else "not_significant"
        elif effect == ("not_significant" if drop else "significant") and (
            fit["single_check"] != "pass" or not fit.get("delta")
        ):
            effective = "uncertain"
        else:
            effective = effect
        if effect != effective:
            warn(
                f"{ident}: {effect} conflicts with fit evidence, using {effective}",
                stacklevel=2,
            )
        decisions[ident] = {
            "effect": effective,
            "reason": explanation(item, "reason"),
            "edit": fit["edit"],
        }
        if effective == "uncertain":
            uncertain += 1
        elif effective == ("not_significant" if drop else "significant"):
            required.append(fit["edit"])
    total = len(decisions)
    if not total:
        raise ValueError("No add/drop comparisons")
    minority = (
        uncertain / total < states_thr
        if states_thr > 0
        else (not uncertain or boolean(answer, "uncertain_is_minority"))
    )
    return {
        "effects": decisions,
        "required_edit": required,
        "uncertain_count": uncertain,
        "state_count": total,
        "uncertain_is_minority": minority,
        "scan_supported": minority and not required,
    }


def ranking(answer, eligible):
    ident = answer.get("source")
    if not isinstance(ident, str) or ident not in eligible:
        raise ValueError("source must be one exact key of eligible: " + repr(list(eligible)))
    reason = explanation(answer, "rationale")
    if not reason:
        raise ValueError("rationale must explain why this fit wins")
    return {"source": ident, "model": eligible[ident]["model"], "rationale": reason}
