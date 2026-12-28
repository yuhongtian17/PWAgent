"""Collect independent validation failures and apply replacements only at those paths."""
import json
from copy import deepcopy
from warnings import warn


class RepairNeeded(ValueError):
    def __init__(self, issues, details):
        self.fields = [{"path": list(p), "error": message, **details.get(p, {})}
                       for p, message in issues.items()]
        super().__init__(" | ".join(f"{'.'.join(map(str,p))}: {m}" for p,m in issues.items()))


class Checks:
    def __init__(self):
        self.issues = {}
        self.details = {}

    def check(self, path, fn, *args, **kwargs):
        try:
            return fn(*args, **kwargs)
        except ValueError as exc:
            self.error(path, str(exc))

    def error(self, path, message, **details):
        path = path if isinstance(path, tuple) else (path,)
        # A replacement of a whole item subsumes problems inside the item.
        if any(path[:i] in self.issues for i in range(1, len(path))):
            return
        for existing in list(self.issues):
            if existing[:len(path)] == path:
                del self.issues[existing]
                self.details.pop(existing, None)
        self.issues[path] = message
        self.details[path] = details

    def finish(self):
        if self.issues:
            raise RepairNeeded(self.issues, self.details)


def replace(doc, path, value):
    target = doc
    for n,key in enumerate(path[:-1]):
        if isinstance(target, dict):
            kind = list if isinstance(path[n+1], int) else dict
            if not isinstance(target.get(key), kind):
                target[key] = kind()
        target = target[key]
    target[path[-1]] = value


class Draft(dict):
    """Check locked slots before replacements so a new duplicate cannot evict a good slot."""

    def __init__(self, data, fields):
        super().__init__(data)
        self.replacements = {tuple(f["path"]) for f in fields}


def validation_order(answer, name, items):
    replacements = getattr(answer, "replacements", ())
    return sorted(enumerate(items), key=lambda pair: (name, pair[0]) in replacements)


class Repair:
    """One issue may concern a whole collection or one item, never both."""
    def __init__(self, saved=None):
        self.pending = saved

    def instruction(self):
        if not self.pending:
            return {}
        fields = self.pending["fields"]
        keys = {"summary","suggestions","scan_rechecks","effects","diagnostics","broad_agreement",
                "evidence","changes","reopen","observations","models","priority","source",
                "responses","rationale","reviews"}
        draft = {k:deepcopy(v) for k,v in self.pending["draft"].items() if k in keys}
        requested, options, example = {}, {}, {}
        for index, raw in enumerate(fields, 1):
            field = dict(raw)
            path = field["path"]
            replace(draft, path, f"<repair {index}>")
            if "choices" in field:
                group = field.get("choose_from", "sources")
                options[group] = field.pop("choices")
                field["choose_from"] = group
            requested[str(index)] = field
            if path[0] == "priority" and len(path) == 2:
                value = {"model_id": "<unused ID from choose_from>", "reason": "<evidence>"}
            elif path[0] == "responses" and len(path) == 2:
                value = {"decision": "revise", "reason": "<consistent comparison>"}
            else:
                value = "<replacement value using the required type for this path>"
            example[str(index)] = value
        instruction = (
            "Correct this task only. Return one JSON object with a repairs dictionary. Its keys are "
            "the repair numbers below, not rank numbers or field names. Paths use zero-based indices. "
            "Replace each hole with the requested value itself, not a wrapper. Keep all other entries "
            "unchanged. Reconcile dependent explanations with the corrected choices. "
            "For choose_from use ONLY an exact entry from the named repair_options list. "
            "Each model may fill at most one position. Never copy placeholders or a rejected choice."
        )
        if any(field["failures"] > 1 for field in fields):
            instruction += (" The same field has failed repeatedly. Rebuild it from the allowed values "
                            "and evidence. Rewording a reason cannot correct an invalid ID.")
        return {"repair": instruction, "locked_draft": draft, "repair_fields": requested,
                "repair_options": options, "repair_shape": {"repairs": example}}

    def validate(self, answer, validator):
        if self.pending:
            draft = deepcopy(self.pending["draft"])
            changes = answer.get("repairs")
            if not isinstance(changes, dict):
                warn("Expected repairs. Taking only requested fields from the supplied object.")
            for index, field in enumerate(self.pending["fields"], 1):
                path = field["path"]
                try:
                    if isinstance(changes, dict):
                        value = changes[str(index)]
                    else:
                        value = answer
                        for k in path:
                            value = value[k]
                except (KeyError, IndexError, TypeError):
                    continue
                replace(draft, path, value)
            answer = Draft(draft, self.pending["fields"])
        try:
            return validator(answer)
        except RepairNeeded as exc:
            prior = {tuple(f["path"]):f for f in (self.pending or {}).get("fields", [])}
            # Missing fields can be encountered in a different order on a partial
            # repair. Keep the order of outstanding holes stable between requests.
            positions = {path:n for n,path in enumerate(prior)}
            exc.fields.sort(key=lambda f: positions.get(tuple(f["path"]), len(prior)))
            draft = deepcopy(dict(answer))
            for field in exc.fields:
                path = field["path"]
                field["failures"] = 1 + prior.get(tuple(path), {}).get("failures", 0)
                # A previously well-formed but now inconsistent explanation must
                # actually be replaced, even if the reply omits its repair key.
                if field.get("dependent"):
                    replace(draft, path, None)
            self.pending = {"draft": draft, "fields": exc.fields}
            raise


def truncated_prefix(text, decoder):
    """Recover completed values before EOF. Never invent missing characters in strings."""
    if not text.startswith("{"):
        return None
    pos = 0
    def skip():
        nonlocal pos
        while pos < len(text) and text[pos].isspace():
            pos += 1

    def container():
        nonlocal pos
        mapping = text[pos] == "{"
        result = {} if mapping else []
        pos += 1
        while True:
            skip()
            if pos == len(text):
                return result, False
            if text[pos] == ("}" if mapping else "]"):
                pos += 1
                return result, True
            if mapping:
                try:
                    name, pos = decoder.raw_decode(text, pos)
                except json.JSONDecodeError:
                    return result, False
                if not isinstance(name, str) or name in result:
                    raise ValueError("Ambiguous partial object")
                skip()
                if pos == len(text) or text[pos] != ":":
                    return result, False
                pos += 1
                skip()
            complete = True
            if pos == len(text):
                return result, False
            if text[pos] in "[{":
                value, complete = container()
            else:
                try:
                    value, pos = decoder.raw_decode(text, pos)
                except json.JSONDecodeError:
                    return result, False
            if mapping:
                result[name] = value
            else:
                result.append(value if complete else None)
            if not complete:
                return result, False
            skip()
            if pos == len(text):
                return result, False
            if text[pos] == ",":
                pos += 1
            elif text[pos] != ("}" if mapping else "]"):
                raise ValueError("Invalid partial container")
    try:
        result, complete = container()
        return result if result and not complete else None
    except ValueError:
        return None
