"""Validate Student replies by independent unit. Preserve every accepted unit on retry."""
import re
from warnings import warn

from pwagent.system.utils import apply_edits
from pwagent.system.history import model_id
from pwagent.system.queueing import materialize
from pwagent.system.repair import Checks, validation_order
from pwagent.teacher.teacher_api_validator import explanation, label


def model_item(item, names, history):
    if not isinstance(item, dict):
        raise ValueError("Provide a model object with edit and reason")
    base = item.get("base", None)
    previous = []
    if history is not None and base != "new":
        base = history.resolve_fit(base)
        previous = history.fits[base]["model"]
    row = apply_edits(item.get("edit"), previous, names)
    if len(row["edit"]) != len(item["edit"]):
        raise ValueError("Give only valid signed changes relative to base. [] is an intentional repeat.")
    count = history.count(row["model"]) if history is not None else 0
    mid = model_id(row["model"])
    if history is not None:
        row.update(base=base, base_model_id=model_id(previous),
                   prior_fit_ids=list(history.by_model.get(mid, ())))
    return {**row, "model_id": mid, "prior_count": count}


def models(answer, names, history, checks):
    items = answer.get("models")
    cap = len(names) + 1
    valid, skipped = {}, set()
    if "priority" in answer and not items:
        checks.error("models", f"This is a single-fit batch, not baseline ranking. Provide 1..{cap} "
                     "model objects, each with edit and reason" + (" and a base" if history else ""))
        return valid, skipped
    if not isinstance(items, list) or not 1 <= len(items) <= cap:
        checks.error("models", f"Supply 1..{cap} models")
        return valid, skipped
    positions = {}
    for index, item in validation_order(answer, "models", items):
        slot = ("models", index)
        row = checks.check(slot, model_item, item, names, history)
        if not row:
            continue
        model = model_id(row["model"])
        if row["prior_count"] >= 2:
            warn(f"Skipping {model}: already proposed twice by Student")
            skipped.add(model)
        elif model in valid:
            checks.error(slot, f"{model} already occurs at models[{positions[model]}]. "
                         "Choose a different set for this single fit.")
        else:
            positions[model] = index
            valid[model] = {**row, "reason": checks.check(slot+("reason",), explanation, item, "reason")}
    if not valid and not checks.issues:
        checks.error("models", f"All exhausted ({sorted(skipped)}). Supply at least one eligible model.")
    return {model:valid[model] for model in sorted(valid,key=positions.get)}, skipped


def initial(answer, names):
    checks = Checks()
    valid, _ = models(answer, names, None, checks)
    reason = checks.check("rationale", explanation, answer, "rationale")
    checks.finish()
    return {"models": list(valid.values()), "rationale": reason}


def responses(answer, guide, checks, accepted=None):
    supplied = answer.get("responses")
    expected = {str(i): item for i,item in enumerate(guide["suggestions"], 1)}
    if not isinstance(supplied, dict):
        checks.error("responses", f"Provide a dictionary for suggestion keys {list(expected)}")
        return {}
    if supplied.keys() - expected.keys():
        warn("Ignoring responses outside the current suggestions")
    replies = {}
    for number, suggestion in expected.items():
        reply = supplied.get(number)
        slot = ("responses", number)
        if not isinstance(reply, dict):
            checks.error(slot, "Give decision (accept, revise, reject) and reason")
            continue
        decision = checks.check(slot+("decision",), label, reply.get("decision"),
                                ("accept", "revise", "reject"), number)
        if (accepted is not None and decision == "accept" and suggestion["action"] == "fit"
                and model_id(suggestion["model"]) not in accepted):
            checks.error(slot, "Target is absent from locked proposals. Revise or reject with evidence.")
        replies[number] = {"decision": decision,
                           "reason": checks.check(slot+("reason",), explanation, reply,"reason"),
                           "source": suggestion["base"], "model_id": model_id(suggestion["model"]),
                           "edit": suggestion["edit"],
                           "teacher_reason": suggestion["reason"]}
    return replies


def evidence_ids(ids, info, history):
    if (not isinstance(ids, list) or len(ids) < 2 or
            not all(isinstance(i,str) and i in history.fits for i in ids)
            or len(set(ids)) != len(ids)):
        raise ValueError(f"Use distinct historical IDs. Valid example: {info['examples'][:2]}")
    if "members" in info:
        if (not set(ids).issubset(info["members"])
                or len({model_id(history.fits[i]["model"]) for i in ids}) < 2):
            raise ValueError(f"Choose different model sets from members, e.g. {info['examples'][:2]}")
    else:
        pairs = info["evidence_pairs"]
        if any(set(ids) == set(pair) for pair in pairs):
            return ids
        controls = dict(pairs)
        if all(i in controls for i in ids):
            # Two affected fits can establish recurrence. Attach each one's own
            # negative control locally, never treat the two as a matched edit.
            return [j for i in ids for j in (i,controls[i])]
        raise ValueError(f"Choose one complete pair or several affected IDs from evidence_pairs, e.g. {info['examples']}")
    return ids


def reviews(answer, topics, history, checks):
    supplied = answer.get("reviews")
    if not isinstance(supplied, dict):
        checks.error("reviews", f"Provide a dictionary with keys {list(topics)}")
        return {}
    if supplied.keys() - topics.keys():
        warn(f"Ignoring inactive reviews {sorted(supplied.keys()-topics.keys())}")
    result = {}
    for topic, info in topics.items():
        entry = supplied.get(topic)
        slot = ("reviews", topic)
        if not isinstance(entry, dict):
            checks.error(slot, f"Supply fit_ids (e.g. {info['examples'][:2]}), decision, reason, counterevidence, implication")
            continue
        result[topic] = {
            "version": info["version"],
            "fit_ids": checks.check(slot+("fit_ids",), evidence_ids, entry.get("fit_ids"), info, history),
            "decision": checks.check(slot+("decision",), label, entry.get("decision"),
                                     ("support", "challenge", "unresolved"), topic),
            **{name: checks.check(slot+(name,), explanation, entry, name)
               for name in ("reason","counterevidence","implication")},
        }
    return result


def proposals(answer, names, history, guide):
    checks = Checks()
    valid, skipped = models(answer, names, history, checks)
    allowed = None if checks.issues else valid.keys() | skipped
    replies = responses(answer, guide, checks, allowed)
    checked = reviews(answer, guide.get("topics", {}), history, checks)
    reopen = answer.get("reopen", [])
    if not isinstance(reopen, list) or len(reopen) > 3:
        checks.error("reopen", "Array of up to three historical comparisons")
        reopen = []
    requests = []
    for i, entry in enumerate(reopen):
        target = entry.get("source") if isinstance(entry, dict) else None
        other = entry.get("compare") if isinstance(entry, dict) else None
        if (not all(isinstance(j, str) and history.fits.get(j, {}).get("model")
                    for j in (target, other)) or target == other):
            checks.error(("reopen",i), "Use distinct existing fit IDs in source and compare")
        else:
            requests.append({"source": target, "compare": other,
                             "reason": checks.check(("reopen",i,"reason"), explanation,entry,"reason")})
    reason = checks.check("rationale", explanation, answer, "rationale")
    checks.finish()
    return {"models": list(valid.values()), "rationale": reason,
            "responses": replies, "reviews": checked, "reopen": requests}


def baseline(answer, history, guide, eligible, size):
    """Lock distinct valid placements, not independent attempts of the same model."""
    checks = Checks()
    raw = answer.get("priority")
    if not isinstance(raw, list):
        checks.error("priority", f"Rank exactly {size} eligible models with model_id and reason. "
                     "No single fits or edits in this step.")
        raw = []
    elif len(raw) < size:
        raw.extend([None] * (size - len(raw)))
    elif len(raw) > size:
        warn(f"Keeping only the first {size} ranked positions allowed by the budget.")
        del raw[size:]
    ranked, seen, rejected = [None]*len(raw), {}, {}
    passes = sum(f["single_check"] == "pass" for f in eligible.values())
    for n,item in validation_order(answer, "priority", raw):
        slot = ("priority", n)
        ref = item.get("model_id") if isinstance(item, dict) else None
        if isinstance(item, dict) and "model_id" not in item and "source" in item:
            ref = item.pop("source")
            warn(f"Interpreting source as model_id at rank {n+1}")
        mid = history.resolve_model(ref)
        if mid is None:
            why = "unknown model ID. Copy a key from the permitted model list"
        elif mid in history.scanned:
            why = f"{mid} already served as a full scan baseline in {history.scan_ids.get(mid, [])}"
        elif mid not in eligible:
            why = f"{mid} has no usable fit"
        elif mid in seen:
            why = f"Duplicate model {mid}, already held at rank {seen[mid]+1}. A different fit is still the same set"
        elif (eligible[mid]["single_check"] == "pass") != (n < passes):
            why = f"{mid} violates the pass-first rule for ranks 1..{min(passes,size)}"
        else:
            if ref != mid:
                warn(f"Normalized fit ID {ref} to its unique model {mid} at rank {n+1}")
            seen[mid] = n
            item["model_id"] = mid
            ranked[n] = {"model_id":mid, "reason":checks.check(slot+("reason",),explanation,item,"reason")}
            continue
        rejected[n] = (ref, mid, why)

    # Compute the available choices only after all valid slots have been reserved.
    for n,(ref,mid,why) in rejected.items():
        passing = n < passes
        choices = [m for m,f in eligible.items() if m not in seen
                   and (f["single_check"] == "pass") == passing]
        checks.error(("priority", n), f"Rank {n+1}, received {ref!r}: {why}. "
                     "Return a different unused model_id and its reason.",
                     rank=n+1, rejected=ref, resolved_model_id=mid,
                     choose_from="passing_models" if passing else "other_models", choices=choices)
    replies = responses(answer, guide, checks)
    reason = checks.check("rationale", explanation,answer,"rationale")
    if rejected or not raw:
        checks.error("rationale", "Explain the corrected priority order, changes from previous, "
                     "and evidence. Refer to models by model_id.", dependent=True)
        affected = {mid for _,mid,_ in rejected.values() if mid}
        aliases = {i for m in affected for i in history.by_model.get(m, ())}
        aliases.update(ref for ref,_,_ in rejected.values() if isinstance(ref,str) and ref)
        for number, reply in replies.items():
            if (not raw or reply["model_id"] in affected or
                    any(re.search(r"(?<![\w-])" + re.escape(ref) + r"(?![\w-])", reply["reason"] or "")
                        for ref in aliases | affected)):
                checks.error(("responses", number), "Reconcile this suggestion with corrected ranks. "
                             "Compare evidence without promoting a second fit of the same set.",
                             dependent=True)
    checks.finish()
    return {**materialize(history, eligible, ranked), "responses": replies, "rationale": reason}


def observations(answer, names):
    supplied = answer.get("observations")
    if not isinstance(supplied, dict) and any(k in answer for k in names):
        warn("Using file paths at top level as observations")
        supplied = answer
    if not isinstance(supplied, dict):
        raise ValueError('Expected {"observations":{"<exact file path>":"text"}}')
    checks = Checks()
    result = {}
    for name in names:
        value = supplied.get(name)
        if isinstance(value, dict) and isinstance(value.get("observation"), str):
            warn(f"Flattened nested observation for {name}")
            value = " ".join(v.strip() for v in value.values() if isinstance(v, str))
        if isinstance(value, str) and value.strip():
            result[name] = value
        else:
            checks.error(("observations",name), "Supply a nonempty observation of this file")
    checks.finish()
    return result
