"""Shared state numbering, configuration and API transport."""

import hashlib
import json
from datetime import datetime
import math
import os
import re
import sys
import time
import warnings
from contextlib import contextmanager
from http.client import HTTPException
from urllib.error import HTTPError, URLError
from urllib.parse import urlsplit
from urllib.request import Request, urlopen
from warnings import warn

import yaml
from pwagent.system.repair import Repair, RepairNeeded, truncated_prefix
from pwagent.system.json_writer import write_json

GROUPS = ("kstp", "kstm", "kk")


DEFAULT_API_URL = "https://zgc.apihy.com/v1"
DEFAULT_API_KEY = "replace-with-the-api-keys-provided-by-your-supplier"
DEFAULT_API_MODEL = "gpt-6-astra"


def read_yaml(path):
    with path.open(encoding="utf-8-sig") as stream:
        value = yaml.safe_load(stream)
    if not isinstance(value, dict):
        raise ValueError(f"Expected a YAML mapping in {path}")
    return value


def state_file(pwa, rd):
    return pwa / "config" / f"States_phiss_fix_{rd}.yaml"


def read_states(path):
    mapping = read_yaml(path)
    states = {}
    for group in GROUPS:
        names = mapping.get(group)
        if names is None:
            names = []
        if not isinstance(names, list) or not all(isinstance(n, str) for n in names):
            raise ValueError(f"Expected a list of state names for {group} in {path}")
        states[group] = names
    return states


def state_key(states):
    return tuple(tuple(sorted(states[group])) for group in GROUPS)


def candidate_names(states):
    positive, negative = states["kstp"], states["kstm"]
    if any(not n.endswith("p") for n in positive) or sorted(
        n[:-1] + "m" for n in positive
    ) != sorted(negative):
        raise ValueError("The charged catalog must contain matching kstp/kstm partners")
    names = [n + "/m" for n in positive] + states["kk"]
    if (
        not names
        or len(set(names)) != len(names)
        or any(not n or n.endswith("p/m") for n in states["kk"])
    ):
        raise ValueError("Expected a nonempty catalog with distinct logical waves")
    return names


def expand(candidates, model=None):
    """Expand IDs in catalog order. A charged pair is indivisible."""
    if model is None:
        model = range(1, len(candidates) + 1)
    if any(type(i) is not int or not 1 <= i <= len(candidates) for i in model) or len(
        set(model)
    ) != len(model):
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
    ids = [
        i
        for i, name in enumerate(candidates, 1)
        if (
            name[:-2] in states["kstp"]
            if name.endswith("p/m")
            else name in states["kk"]
        )
    ]
    if state_key(expand(candidates, ids)) != state_key(states):
        raise ValueError(
            f"Unknown, duplicated or unpaired states in fitted model: {states}"
        )
    return ids


def difference(previous, model):
    return [-i for i in previous if i not in model] + [
        i for i in model if i not in previous
    ]


def valid_edits(items, previous, candidates):
    if not isinstance(items, list):
        raise ValueError("edit must be an array of signed integer candidate IDs")
    unique = {}
    for i in items:
        if type(i) is not int or not 1 <= abs(i) <= len(candidates):
            warn(
                f"Skipping invalid edit {i!r}, expected an integer ID in ±1..{len(candidates)}",
                stacklevel=2,
            )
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
            warn(
                f"Skipping removal of {-i} ({name}), absent from the baseline",
                stacklevel=2,
            )
        else:
            edits.append(i)
    return edits


def apply_edits(items, previous, candidates):
    edits = valid_edits(items, previous, candidates)
    model = sorted(set(previous).symmetric_difference(abs(i) for i in edits))
    if not model:
        raise ValueError("The resulting amplitude is empty. Choose a nonempty model.")
    return {"edit": edits, "model": model}


def result_directories(pwa):
    found = {}
    for path in pwa.iterdir():
        match = re.fullmatch(r"(?:output|jobs)_(0|[1-9]\d*)", path.name)
        if match and path.is_dir():
            found.setdefault(int(match[1]), []).append(path)
    return found


@contextmanager
def workflow_lock(pwa):
    """Serialize writers to the journal and the shared, numbered fit directories."""
    path = pwa / "config" / ".pwagent.lock"
    with path.open("a+b") as stream:
        try:
            if os.name == "nt":
                import msvcrt

                stream.seek(0)
                msvcrt.locking(stream.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl

                fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError as exc:
            raise RuntimeError(
                f"Cannot acquire the workflow lock {path}: {exc}"
            ) from exc
        yield  # Closing the file releases the OS lock, also after an interruption.


def chat_endpoint(url):
    base = url.rstrip("/")
    parts = urlsplit(base)
    if (
        parts.scheme not in ("http", "https")
        or not parts.netloc
        or parts.query
        or parts.fragment
        or parts.username
    ):
        raise ValueError("Invalid HTTP(S) API URL")
    if not parts.path:
        base += "/v1"
    return base if base.endswith("/chat/completions") else base + "/chat/completions"


def response_content(response):
    try:
        choice = response["choices"][0]
        message = choice["message"]
        content = message["content"]
        if choice.get("finish_reason") not in (None, "stop", "length") or message.get("refusal"):
            raise ValueError("The response was refused or did not finish normally")
        if not isinstance(content, str) or not content.strip():
            raise ValueError("The response contains no text")
        return content
    except (KeyError, IndexError, TypeError, AttributeError) as exc:
        raise ValueError("Expected choices[0].message.content") from exc


def unique_keys(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(
                f"Repeated JSON key {key!r}; provide one value for this field"
            )
        result[key] = value
    return result


def reject_nonfinite(value):
    raise ValueError(f"Invalid nonfinite JSON value: {value}")


def finite_float(text):
    value = float(text)
    if not math.isfinite(value):
        reject_nonfinite(text)
    return value


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def select_file(pwa):
    return pwa / "config/States_phiss_select.json"


def trajectory_file(pwa):
    return pwa / "config/States_phiss_trajectory.json"


def audit_file(pwa, name):
    path = pwa / "config/audit" / name
    path.parent.mkdir(exist_ok=True)
    return path


def checked_answer(content, validate):
    """Recover only an unambiguous complete object. Keep strict key/number checks."""
    decoder = json.JSONDecoder(object_pairs_hook=unique_keys, parse_constant=reject_nonfinite,
                               parse_float=finite_float)
    text = content.strip()
    if text.startswith('"'):
        wrapped = decoder.decode(text)
        if not isinstance(wrapped, str) or not wrapped.lstrip().startswith("{"):
            raise ValueError("Return an object with named fields, not a string")
        warn("Unwrapped a JSON-encoded object string")
        text = wrapped.strip()
    start = text.find("{")
    if start < 0 or any(c in text[:start] for c in "[]}") or re.match(
        r'^(?:["\d,+-]|true\b|false\b|null\b)', text
    ):
        raise ValueError("Expected one JSON object beginning with {, not an array or quoted reply")
    if start:
        warn("Ignored prose or Markdown before the JSON object")
    text = text[start:]
    # Never change commas, braces or escapes inside a quoted string.
    cleaned = re.sub(r'"(?:[^"\\]|\\.)*"|,(?=\s*[}\]])',
                     lambda m: "" if m[0] == "," else m[0], text)
    if cleaned != text:
        warn("Removed trailing commas from JSON")
    try:
        answer, end = decoder.raw_decode(cleaned)
    except json.JSONDecodeError as exc:
        if exc.pos >= len(cleaned)-1 or (exc.msg.startswith("Unterminated string")
                                         and '"' not in cleaned[exc.pos+1:]):
            draft = truncated_prefix(cleaned, decoder)
            if draft:
                try:
                    result = validate(draft)
                except RepairNeeded:
                    warn("Truncated JSON. Retaining complete validated entries for repair.")
                    raise
                if exc.pos >= len(cleaned) and exc.msg.startswith("Expecting ',' delimiter"):
                    warn("Recovered an otherwise complete object missing final delimiters")
                    return result
        around = cleaned[max(0, exc.pos - 30):exc.pos + 30]
        raise ValueError(f"{exc}; near {around!r}. Check quotes, commas and closing brackets.") from exc
    tail = cleaned[end:].strip()
    if tail:
        if re.fullmatch(r"[}\]\s]+", tail.removesuffix("```").strip()):
            warn("Removed redundant closing brackets after a complete JSON object")
        elif re.search(r"[\[\]{}]", tail) or re.match(r'^(?:["\d,+-]|true\b|false\b|null\b)', tail):
            raise ValueError("Multiple values or ambiguous JSON suffix. Return exactly one object.")
        else:
            warn("Ignored prose or Markdown after the JSON object")
    return validate(answer)


def ask(args, path, dialogue, step, prompt, context, images, validate):
    """Save all requests, original images, responses and repair messages to this agent's audit."""
    if not args.api_key.strip() or args.api_key == DEFAULT_API_KEY:
        raise ValueError("Supply a provider key with --api-key or PWA_API_KEY")
    from pwagent.system.memory import request_memory, WORKFLOW
    pwa = path.parents[2] if path.parent.name == "audit" else None
    if not dialogue and path.is_file():
        dialogue.extend(read_json(path))
    endpoint = chat_endpoint(args.api_url)
    # Only the same unfinished task in this audit can resume. Explicit rollback
    # moves its audit away. Hash inputs including plots, without duplicating them in memory.
    digest = hashlib.sha256()
    for part in (step, prompt, WORKFLOW, context, args.api_model, endpoint, *images):
        digest.update(json.dumps(part, sort_keys=True, ensure_ascii=False, allow_nan=False).encode())
    task = digest.hexdigest()
    previous = next((x for x in reversed(dialogue) if x.get("task") == task), None)
    if previous and "validated" in previous:
        print(f"Resuming validated {step} in {path.name}", flush=True)
        return previous["validated"]
    repair = Repair(previous.get("pending") if previous else None)
    exchange = {"task": task, "step": step, "endpoint": endpoint, "attempts": [],
                "context_fields": sorted(context), "independent": True}
    if "fit_id" in context:
        exchange["model_id"] = context.get("model_id")
        exchange["fit_id"] = context["fit_id"]
        exchange["compared_with"] = list(context["comparisons"])
        if "fast_counterpart" in context:
            exchange["paired_with"] = context["fast_counterpart"]["fit_id"]
    if repair.pending:
        exchange["pending"] = repair.pending
    dialogue.append(exchange)
    failures = [f["error"] for f in repair.pending["fields"]] if repair.pending else []
    title = step + " " + str(context.get("fit_id", path.name.split(".")[0]))
    for attempt in range(1, args.max_attempts + 1):
        # A retry is a fresh request. Only explicit validation facts survive.
        extra = request_memory(pwa, args, step) if pwa else {}
        revised = {**extra, **context}
        if repair.pending:
            revised.update(validation_errors=[f["error"] for f in repair.pending["fields"]],
                           **repair.instruction())
            if failures and failures[-1] != " | ".join(revised["validation_errors"]):
                revised["last_failure"] = failures[-1]
            if step == "baseline" and revised["repair_options"]:
                # The valid positions stay in locked_draft. Limit the choice table
                # to alternatives that can actually fill a hole on this attempt.
                allowed = {mid for group in revised["repair_options"].values() for mid in group}
                revised["eligible"] = {mid:f for mid,f in context["eligible"].items() if mid in allowed}
                revised["repair_scope"] = ("eligible now contains only unused alternatives. "
                                           "Already locked ranks remain valid. guide and previous "
                                           "are evidence only, never a list of permitted replacements.")
                if any(f["failures"] > 1 for f in repair.pending["fields"]):
                    # Keep the measurements. Drop old ranking prose that encouraged a repeated ID.
                    revised["previous"] = [{"model_id": r["model_id"]} for r in context["previous"]]
                    revised["guide"] = {"suggestions": [
                        {k:s[k] for k in ("model_id","action","edit","reason") if k in s}
                        for s in context["guide"]["suggestions"]]}
                    revised.pop("observations", None)
        elif failures:
            revised.update(validation_errors=failures[-1:],
                           retry_instruction="No validated draft could be recovered. Return one complete "
                           "JSON object matching the task schema. Correct the reported error.")
        instructions = WORKFLOW + prompt
        if repair.pending:
            instructions += ("\nREPAIR ONLY: follow repair_fields, repair_options and repair_shape. "
                             "The original example defines types only. Return only the numbered holes "
                             "inside repairs. Do not repeat or replace any locked entries.")
        messages = [{"role": "system", "content": instructions},
                    {"role": "user", "content": [
                        {"type": "text", "text": json.dumps(revised, ensure_ascii=False, allow_nan=False)},
                        *images]}]
        payload = {"model": args.api_model, "messages": messages, "stream": False}
        timestamp = datetime.now().astimezone().isoformat(timespec="seconds")
        record = {"request": payload, "started_at": timestamp}
        exchange["attempts"].append(record)
        write_json(path, dialogue)
        request = Request(
            endpoint,
            data=json.dumps(payload, ensure_ascii=False).encode(),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        request.add_unredirected_header("Authorization", "Bearer " + args.api_key)
        try:
            print(f"{datetime.now().astimezone().isoformat(timespec='seconds')}: Calling MLLM ({title}) ...", flush=True)
            with urlopen(request, timeout=args.timeout) as reply:
                raw = reply.read().decode("utf-8", errors="replace")
        except HTTPError as exc:
            with exc:
                record.update(
                    http_status=exc.code,
                    response=exc.read()
                    .decode(errors="replace")
                    .replace(args.api_key, "[redacted]"),
                )
            error = f"HTTP {exc.code}"
            if exc.code not in (408, 409, 425, 429) and exc.code < 500:
                write_json(path, dialogue)
                raise RuntimeError(f"{error}. See {path}") from exc
        except (URLError, OSError, HTTPException) as exc:
            error = f"Transport failure: {exc}"
        else:
            content = ""
            try:
                record["response"] = raw.replace(args.api_key, "[redacted]")
                content = response_content(json.loads(raw))
                with warnings.catch_warnings(record=True) as notices:
                    warnings.simplefilter("always")
                    try:
                        effective = checked_answer(content, lambda a: repair.validate(a, validate))
                    finally:
                        record["warnings"] = [str(n.message) for n in notices]
                        for message in record["warnings"]:
                            print(f"Warning ({title}): {message}", file=sys.stderr)
                exchange.pop("pending", None)
                exchange["validated"] = effective
                record["accepted"] = True
                write_json(path, dialogue)
                return effective
            except (ValueError, RecursionError, OverflowError) as exc:
                error = str(exc)
                failures.append(error)
        if repair.pending:
            exchange["pending"] = repair.pending
        record["error"] = error
        write_json(path, dialogue)
        print(
            f"Error ({title}, attempt {attempt}/{args.max_attempts}): {error}",
            file=sys.stderr,
        )
        if attempt < args.max_attempts and "response" not in record:
            time.sleep(min(attempt, 5))
    raise RuntimeError(f"{step}: exhausted {args.max_attempts} attempts. See {path}")
