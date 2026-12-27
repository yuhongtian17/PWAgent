"""Collect independent validation failures and apply replacements only at those paths."""
import json
from copy import deepcopy
from warnings import warn


class RepairNeeded(ValueError):
    def __init__(self, issues):
        self.fields = [{"path": list(p), "error": message} for p, message in issues.items()]
        super().__init__(" | ".join(f"{'.'.join(map(str,p))}: {m}" for p,m in issues.items()))


class Checks:
    def __init__(self):
        self.issues = {}

    def check(self, path, fn, *args, **kwargs):
        try:
            return fn(*args, **kwargs)
        except ValueError as exc:
            self.error(path, str(exc))

    def error(self, path, message):
        self.issues[path if isinstance(path, tuple) else (path,)] = message

    def finish(self):
        if self.issues:
            raise RepairNeeded(self.issues)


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
        for index, field in enumerate(fields, 1):
            replace(draft, field["path"], f"<repair {index}>")
        return {
            "repair": "ONLY replace the numbered holes. All other entries are locked. "
                      "Use zero-based array paths. Return only the replacements as JSON, "
                      "with one key per number, no surrounding original fields. "
                      'Example for one missing explanation: {"repairs":{"1":"Evidence from the control."}}',
            "locked_draft": draft,
            "repair_fields": {str(i): f for i, f in enumerate(fields, 1)},
        }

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
            self.pending = {"draft": dict(answer), "fields": exc.fields}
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
