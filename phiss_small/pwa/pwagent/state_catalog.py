"""One-based wave IDs, paired expansion and the round-indexed selection ledger."""

import json
from warnings import warn

from analyze_api import write_json
from trajectory import read_states, state_key


def catalog_file(pwa):
    return pwa / "config" / "States_phiss_all.json"


def read_catalog(pwa):
    return json.loads(catalog_file(pwa).read_text(encoding="utf-8"))


def candidate_names(states):
    positive, negative = states["kstp"], states["kstm"]
    if (any(not n.endswith("p") for n in positive)
            or sorted(n[:-1] + "m" for n in positive) != sorted(negative)):
        raise ValueError("The charged catalog must contain matching kstp/kstm partners")
    names = [n + "/m" for n in positive] + states["kk"]
    if not names or len(set(names)) != len(names) or any(not n or n.endswith("p/m") for n in states["kk"]):
        raise ValueError("Expected a nonempty catalog with distinct logical waves")
    return names


def expand(candidates, model=None):
    """Expand IDs in catalog order. A charged pair is indivisible."""
    if model is None:
        model = range(1, len(candidates) + 1)
    if any(type(i) is not int or not 1 <= i <= len(candidates) for i in model) or len(set(model)) != len(model):
        raise ValueError(f"Invalid model IDs: {model}")
    states = {"kstp": [], "kstm": [], "kk": []}
    for i in sorted(model):
        name = candidates[i - 1]
        if name.endswith("p/m"):
            states["kstp"].append(name[:-2])
            states["kstm"].append(name[:-3] + "m")
        else:
            states["kk"].append(name)
    return states


def model_ids(candidates, states):
    ids = [i for i, name in enumerate(candidates, 1)
           if (name[:-2] in states["kstp"] if name.endswith("p/m") else name in states["kk"])]
    if state_key(expand(candidates, ids)) != state_key(states):
        raise ValueError(f"Unknown, duplicated or unpaired states in fitted model: {states}")
    return ids


def difference(previous, model):
    return [-i for i in previous if i not in model] + [i for i in model if i not in previous]


def valid_edits(items, previous, candidates):
    if not isinstance(items, list):
        raise ValueError("edits must be an array of signed integer candidate IDs")
    unique = {}
    for i in items:
        if type(i) is not int or not 1 <= abs(i) <= len(candidates):
            warn(f"Skipping invalid edit {i!r}, expected an integer ID in ±1..{len(candidates)}", stacklevel=2)
        elif i in unique:
            warn(f"Skipping repeated edit {i}", stacklevel=2)
        else:
            unique[i] = None
    edits = []
    for i in unique:
        name = candidates[abs(i) - 1]
        if -i in unique:
            if i > 0:
                warn(f"Skipping conflicting +{i} and -{i} for {name}", stacklevel=2)
        elif i > 0 and i in previous:
            warn(f"Skipping addition of {i} ({name}), already present", stacklevel=2)
        elif i < 0 and -i not in previous:
            warn(f"Skipping removal of {-i} ({name}), absent from the baseline", stacklevel=2)
        else:
            edits.append(i)
    return edits


def apply_edits(items, previous, candidates):
    edits = valid_edits(items, previous, candidates)
    model = sorted(set(previous).symmetric_difference(abs(i) for i in edits))
    if not model:
        raise ValueError("The resulting amplitude is empty. Choose a nonempty model.")
    return {"edits": edits, "model": model}


def initialize_catalog(journal, resume):
    """Read the YAML once at startup. Never reinterpret a saved ID after a catalog change."""
    pwa = journal.pwa
    names = candidate_names(read_states(pwa / "config" / "States_phiss_all.yaml"))
    saved = read_catalog(pwa) if resume and catalog_file(pwa).is_file() else None
    if saved and saved["rounds"] and saved["candidates"] != names:
        raise ValueError("Candidate order changed since the saved run. Restore the original catalog to resume.")
    if resume and journal.data.get("candidates", names) != names:
        raise ValueError("Candidate order differs from the saved trajectory")
    journal.data["candidates"] = names
    if not saved or saved["candidates"] != names:
        sync_catalog(journal)


def sync_catalog(journal):
    """Rebuild the compact index from the checkpoint, including pending reviews on rewind."""
    candidates = journal.data["candidates"]
    rounds = {}
    ledger = {"candidates": candidates, "rounds": rounds}
    for row in journal.rounds:
        rd = row["rd"]
        prior = rounds.get(str(rd - 1))
        if "review_plan" in row:
            if prior is None:
                raise ValueError(f"Missing numbered baseline for review in round {rd}")
            prior["review"] = row["review_plan"]["combos"]
        selection = row.get("selection")
        if not selection:
            continue
        previous = prior["model"] if prior else []
        model = model_ids(candidates, selection["states"])
        edits = selection.get("edits", difference(previous, model))
        if (selection.get("model", model) != model or apply_edits(edits, previous, candidates)
                != {"edits": edits, "model": model}):
            raise ValueError(f"Inconsistent recorded selection for round {rd}")
        selection.update(edits=edits, model=model)
        entry = {"edits": edits, "model": model}
        if row.get("final"):
            ledger["best"] = {"round": rd, **entry}
        else:
            rounds[str(rd)] = entry
    write_json(catalog_file(journal.pwa), ledger)
    return ledger
