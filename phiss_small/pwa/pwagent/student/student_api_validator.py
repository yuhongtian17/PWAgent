"""Validate proposed batches and preserve usable, path-matched observations."""
from warnings import warn

from pwagent.system.utils import apply_edits, expand


def rationale(answer):
    text = answer.get("rationale")
    if isinstance(text, str) and text.strip():
        return text.strip()
    warn("Missing selection rationale")
    return ""


def initial(answer, names):
    row = apply_edits(answer.get("edit"), [], names)
    states = expand(names, row["model"])
    for key, waves in expand(names).items():
        if not len(waves)//2 <= len(states[key]) <= (len(waves)+1)//2:
            warn(f"{key}: initial selection differs from the requested half")
    return {"models": [row], "rationale": rationale(answer)}


def proposals(answer, names, bases, tried, guide):
    items = answer.get("models")
    cap = len(names) + 1
    if not isinstance(items, list) or not 1 <= len(items) <= cap:
        raise ValueError(f"models must contain 1..{cap} objects with base and edit")
    seen = set(map(tuple, tried))
    required = set(guide.get("required_edit", []))
    result = []
    for i, item in enumerate(items, 1):
        base = item.get("base") if isinstance(item, dict) else None
        if not isinstance(base, str) or base not in bases:
            raise ValueError(f"models[{i-1}].base must be an exact fit ID in bases")
        row = apply_edits(item.get("edit"), bases[base], names)
        key = tuple(row["model"])
        if key in seen:
            raise ValueError(f"Model {i} {key} duplicates a previous single fit or batch member. "
                             "Choose different edits or remove that duplicate.")
        seen.add(key)
        required.difference_update(row["edit"])
        result.append({"base": base, **row})
    if required:
        raise ValueError(f"Cover these scan-supported edits across the models: {sorted(required)}")
    responses = answer.get("responses")
    responses = responses if isinstance(responses, dict) else {}
    for i in range(1, len(guide["suggestions"])+1):
        v = responses.get(str(i))
        if not isinstance(v, str) or not v.strip():
            warn(f"Missing response to suggestion {i}")
    return {"models": result, "rationale": rationale(answer), "responses": responses}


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
