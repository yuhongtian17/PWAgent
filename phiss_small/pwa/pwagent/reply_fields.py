"""Normalize presentation differences at the boundary of a model reply."""

import json
import math
import re
from warnings import warn


def description(item, key, parent=""):
    """Prose and structured observations have the same downstream use: explanation."""
    value = item.get(key) if isinstance(item, dict) else None
    if isinstance(value, str) and value.strip():
        return value.strip()
    if isinstance(value, (list, dict)) and has_observation(value):
        return json.dumps(value, ensure_ascii=False, allow_nan=False)
    field = f"{parent}.{key}" if parent else key
    warn(f"{field}: missing explanation", stacklevel=2)
    return ""


def has_observation(value):
    if isinstance(value, (dict, list)):
        return any(has_observation(v) for v in (value.values() if isinstance(value, dict) else value))
    return bool(value.strip()) if isinstance(value, str) else type(value) in (int, float)


def measurement(value, field):
    """An approximate plot reading is still one numerical estimate in the specified units."""
    if isinstance(value, str):
        token = re.sub(r"^[~≈]\s*", "", value.strip())
        if re.fullmatch(r"[+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?", token):
            value = float(token)
    if type(value) in (int, float):
        try:
            if math.isfinite(value):
                return value
        except OverflowError:
            pass
    raise ValueError(f"{field} needs one finite number, e.g. 32; explain uncertainty separately")


def choice(value, allowed, field):
    token = value.strip().lower() if isinstance(value, str) else None
    if token not in allowed:
        raise ValueError(f"{field} must be one of {', '.join(allowed)}")
    return token


def string_list(value, field):
    if isinstance(value, str):
        value = [value]
    if not isinstance(value, list) or not all(isinstance(v, str) and v.strip() for v in value):
        raise ValueError(f"{field} needs a list of names or IDs")
    return list(dict.fromkeys(v.strip() for v in value))
