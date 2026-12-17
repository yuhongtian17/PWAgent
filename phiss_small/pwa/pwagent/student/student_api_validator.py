"""Validate proposed batches and preserve usable, path-matched observations."""
from warnings import warn

from pwagent.system.utils import apply_edits
from pwagent.teacher.teacher_api_validator import explanation, label


def initial(answer, names):
    row = apply_edits(answer.get("edit"), [], names)
    return {"models": [row], "rationale": explanation(answer, "rationale")}


def proposals(answer, names, history, guide, retained):
    items = answer.get("models")
    cap = 27
    if not isinstance(items, list) or not 1 <= len(items) <= cap:
        raise ValueError(f"models must contain 1..{cap} objects with base, edit and reason")
    bases = history.bases()
    valid, errors = {}, []
    for i, item in enumerate(items, 1):
        try:
            base = item.get("base") if isinstance(item, dict) else None
            if not isinstance(base, str) or base not in bases:
                raise ValueError("base must be an exact historical fit ID")
            row = apply_edits(item.get("edit"), bases[base], names)
            if item["edit"] and not row["edit"]:
                raise ValueError("No valid edit remains. Use [] only for an intentional repeat.")
            key = tuple(row["model"])
            count = history.count(row["model"])
            if key in valid:
                raise ValueError(f"duplicate {key} in this batch")
            if count > 1:
                raise ValueError(f"{key} has {count} previous Student selections. Compare history or change this item.")
            valid[key] = {"base": base, **row, "prior_count": count,
                          "reason": explanation(item, "reason")}
        except ValueError as exc:
            errors.append(f"Model {i}: {exc}")
    missing = retained - valid.keys()
    if missing:
        errors.append(f"Restore valid models from the previous attempt: {sorted(missing)}")
    if errors:
        if not retained:
            retained.update(valid)
        raise ValueError(" ".join(errors) + f" Keep these valid models unchanged: {sorted(retained)}.")
    responses = answer.get("responses")
    expected = {str(i) for i in range(1, len(guide["suggestions"]) + 1)}
    if not isinstance(responses, dict) or set(responses) != expected:
        raise ValueError(f"responses must contain exactly suggestion keys {sorted(expected)}")
    replies = {}
    for i, suggestion in enumerate(guide["suggestions"], 1):
        reply = responses[str(i)]
        if not isinstance(reply, dict):
            raise ValueError(f"responses.{i} must have decision and reason")
        decision = label(reply.get("decision"), ("accept", "revise", "reject"), f"responses.{i}")
        if (decision == "accept" and suggestion["action"] == "fit"
                and tuple(suggestion["model"]) not in valid):
            raise ValueError(f"Include the accepted target of suggestion {i}, or revise/reject it with evidence")
        replies[str(i)] = {"decision": decision, "reason": explanation(reply, "reason"),
                           "source": suggestion["base"], "edit": suggestion["edit"],
                           "teacher_reason": suggestion["reason"]}
    topics = guide.get("topics", {})
    reviews = answer.get("reviews")
    if not isinstance(reviews, dict) or set(reviews) != set(topics):
        raise ValueError(f"reviews must address each topic exactly once: {list(topics)}")
    checked = {}
    for topic, info in topics.items():
        entry = reviews[topic]
        ids = entry.get("fit_ids") if isinstance(entry, dict) else None
        if (not isinstance(ids, list) or not all(isinstance(i, str) and i in info["examples"]
                                                 for i in ids) or len(set(ids)) < 2):
            raise ValueError(f"reviews.{topic}.fit_ids needs two distinct IDs from {info['examples']}")
        checked[topic] = {
            "fit_ids": ids,
            "decision": label(entry.get("decision"), ("support", "challenge", "unresolved"), topic),
            "reason": explanation(entry, "reason"), "counterevidence": explanation(entry, "counterevidence"),
            "implication": explanation(entry, "implication"),
        }
    reopen = answer.get("reopen", [])
    if not isinstance(reopen, list) or len(reopen) > 3:
        raise ValueError("reopen must be an array of up to three historical comparisons")
    requests = []
    for entry in reopen:
        target = entry.get("source") if isinstance(entry, dict) else None
        other = entry.get("compare") if isinstance(entry, dict) else None
        if (not all(isinstance(i, str) and i in bases for i in (target, other))
                or target == other):
            raise ValueError("reopen needs two distinct existing fit IDs in source and compare")
        requests.append({"source": target, "compare": other, "reason": explanation(entry, "reason")})
    return {"models": list(valid.values()), "rationale": explanation(answer, "rationale"),
            "responses": replies, "reviews": checked, "reopen": requests}


def observations(answer, names):
    supplied = answer.get("observations")
    if not isinstance(supplied, dict) and any(k in answer for k in names):
        warn("Using file paths at top level as observations")
        supplied = answer
    if not isinstance(supplied, dict):
        raise ValueError('Expected {"observations":{"<exact file path>":"text"}}')
    result = {}
    for name in names:
        value = supplied.get(name)
        if isinstance(value, dict) and isinstance(value.get("observation"), str):
            warn(f"Flattened nested observation for {name}")
            value = " ".join(v.strip() for v in value.values() if isinstance(v, str))
        if isinstance(value, str) and value.strip():
            result[name] = value
        else:
            warn(f"Missing observation for {name}")
    if not result:
        raise ValueError("Empty observations. Use the exact file paths as keys and strings as values: "
                         + repr(list(names)))
    return result
