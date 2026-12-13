"""Validate signed Student edits, guide responses and historical model choices."""

from warnings import warn

from pwagent.system.utils import apply_edits, expand


def validate_selection(answer, stage, ledger, guide, eligible):
    previous = ledger["rounds"][-1]["model"] if ledger["rounds"] else []
    names = ledger["candidates"]
    selection = apply_edits(answer.get("edit"), previous, names)
    reason = answer.get("rationale")
    if not isinstance(reason, str) or not reason.strip():
        warn("Missing selection rationale", stacklevel=2)
        reason = ""
    selection["rationale"] = reason
    if eligible is not None:
        source = answer.get("source")
        if not isinstance(source, str) or source not in eligible:
            raise ValueError("Select one exact previously fitted source from eligible")
        if selection["model"] != eligible[source]["model"]:
            raise ValueError(
                "The supplied edits do not yield the selected historical model"
            )
        selection["source"] = source
    elif stage == "single_init":
        states = expand(names, selection["model"])
        for group, waves in expand(names).items():
            if not len(waves) // 2 <= len(states[group]) <= (len(waves) + 1) // 2:
                warn(
                    f"{group}: initial selection differs from the requested half",
                    stacklevel=2,
                )
    elif guide:
        missing = set(guide.get("required_edit", [])) - set(selection["edit"])
        if missing:
            raise ValueError(
                f"Missing changes supported by the scan: {sorted(missing)}"
            )
        responses = answer.get("responses")
        responses = responses if isinstance(responses, dict) else {}
        for number in range(1, len(guide["suggestions"]) + 1):
            if (
                not isinstance(responses.get(str(number)), str)
                or not responses[str(number)].strip()
            ):
                warn(f"Missing response to guide item {number}", stacklevel=2)
        selection["responses"] = responses
    return selection


def observations(answer, names):
    supplied = answer.get("observations")
    supplied = supplied if isinstance(supplied, dict) else {}
    result = {}
    for name in names:
        value = supplied.get(name)
        if isinstance(value, str) and value.strip():
            result[name] = value
        else:
            warn(f"Missing observation for {name}", stacklevel=2)
    return result
