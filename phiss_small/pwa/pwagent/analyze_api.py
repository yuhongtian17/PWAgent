#!/usr/bin/env python3
"""Independent Chat Completions requests with atomic audit and checkpoint writes."""

import hashlib
import json
import math
import os
import re
import sys
import tempfile
import time
import warnings
from contextlib import contextmanager
from http.client import HTTPException
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.parse import urlsplit
from urllib.request import Request, urlopen
from uuid import uuid4

import yaml

from generate_fix_prompt import repair_prompt


DEFAULT_API_URL = "https://zgc.apihy.com/v1"
DEFAULT_API_KEY = "replace-with-the-api-keys-provided-by-your-supplier"
DEFAULT_API_MODEL = "gpt-6-astra"
MAX_ATTEMPTS = 11
UNSUPPORTED_JSON_MODE = set()


def audit_file(pwa, name):
    path = pwa / "config" / "audit" / name
    path.parent.mkdir(parents=True, exist_ok=True)
    return path


def archive_audit(path):
    if path.is_file():
        history = path.parent / "history"
        history.mkdir(exist_ok=True)
        path.replace(history / f"{path.stem}.{uuid4().hex}.json")


def read_yaml(path):
    with path.open(encoding="utf-8-sig") as stream:
        value = yaml.safe_load(stream)
    if not isinstance(value, dict):
        raise ValueError(f"Expected a YAML mapping in {path}")
    return value


@contextmanager
def atomic_output(path):
    tmp = tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", newline="\n",
                                      dir=path.parent, prefix=f".{path.name}.", delete=False)
    try:
        with tmp as stream:
            yield stream
        os.replace(tmp.name, path)
    finally:
        Path(tmp.name).unlink(missing_ok=True)


def write_json(path, value):
    with atomic_output(path) as stream:
        json.dump(value, stream, indent=2, ensure_ascii=False, allow_nan=False)
        stream.write("\n")


def chat_endpoint(url):
    base = url.rstrip("/")
    parts = urlsplit(base)
    if parts.scheme not in ("http", "https") or not parts.netloc or parts.query or parts.fragment or parts.username:
        raise ValueError("Invalid HTTP(S) API URL")
    if not parts.path:
        base += "/v1"
    return base if base.endswith("/chat/completions") else base + "/chat/completions"


def response_content(response):
    try:
        choice = response["choices"][0]
        message = choice["message"]
        content = message["content"]
        if choice.get("finish_reason") not in (None, "stop") or message.get("refusal"):
            raise ValueError("The response was refused or did not finish normally")
        if not isinstance(content, str) or not content.strip():
            raise ValueError("The response contains no text")
        return content
    except (KeyError, IndexError, TypeError, AttributeError) as exc:
        raise ValueError("Expected choices[0].message.content") from exc


def decode_answer(content, step=None):
    text = content.strip()
    fence = re.fullmatch(r"```(?:json)?[^\S\n]*\n(.*?)\n?\s*```", text, re.IGNORECASE | re.DOTALL)
    if fence:
        text = fence[1].strip()
    decoder = json.JSONDecoder(parse_constant=reject_nonfinite, parse_float=finite_float,
                               object_pairs_hook=unique_keys)
    answer, end = decoder.raw_decode(text)
    if step == "select" and isinstance(answer, list):
        answer = {"edits": answer}
    if not isinstance(answer, dict):
        raise ValueError("The reply must be one JSON object")
    # Only a redundant closing brace after a fully parsed object is unambiguous.
    if text[end:].strip() not in ("", "}"):
        raise ValueError(f"Unexpected content after the JSON object at character {end + 1}: {text[end:end + 40]!r}")
    if text[end:].strip():
        warnings.warn("Ignored an extra closing brace after the JSON reply", stacklevel=2)
    return answer


def checked_reply(content, step, validate):
    with warnings.catch_warnings(record=True) as notices:
        warnings.simplefilter("always")
        answer = decode_answer(content, step)
        effective = validate(answer)
    if notices:
        effective["warnings"] = [str(n.message) for n in notices]
        for message in effective["warnings"]:
            print(f"Warning ({step}): {message}", file=sys.stderr)
    return effective


def audit_messages(messages):
    """Keep the dialogue and original image labels without duplicating binary fit products."""
    content = []
    for part in messages[1]["content"]:
        if part["type"] == "image_url":
            image = part["image_url"]
            digest = hashlib.sha256(image["url"].encode("ascii")).hexdigest()
            content.append({"type": "image_reference", "url_sha256": digest, "detail": image.get("detail")})
        else:
            content.append(part)
    return [messages[0], {"role": "user", "content": content}, *messages[2:]]


def unique_keys(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"Repeated JSON key {key!r}; provide one value for this field")
        result[key] = value
    return result


def reject_nonfinite(value):
    raise ValueError(f"Invalid nonfinite JSON value: {value}")


def finite_float(text):
    value = float(text)
    if not math.isfinite(value):
        reject_nonfinite(text)
    return value


def audit_answer(path, rd, step, mode):
    """Recover a recorded decision only from an accepted audit for this phase."""
    if not path.is_file():
        return None
    audit = json.loads(path.read_text(encoding="utf-8"))
    if audit.get("status") != "accepted" or audit.get("round") != rd or audit.get("step") != step:
        return None
    if not audit.get("attempts") or "effective_answer" not in audit:
        return None
    last = audit["attempts"][-1]
    context = json.loads(last["request"]["messages"][1]["content"][0]["text"])
    if context.get("mode") == mode:
        return context, audit["effective_answer"]


def ask(args, audit_path, run_id, rd, step, prompt, context, images, validate, *, independent_part=False):
    result = request_answer(args, audit_path, run_id, rd, step, prompt, context, images, validate,
                            independent_part=independent_part)
    if step not in ("select", "rank") and hasattr(args, "round_dialogues"):
        args.round_dialogues.append(json.loads(audit_path.read_text(encoding="utf-8")))
    return result


def request_answer(args, audit_path, run_id, rd, step, prompt, context, images, validate, *, independent_part):
    """Persist each exchange; downstream callers receive only the validated effective result."""
    endpoint = chat_endpoint(args.api_url)
    api_key = args.api_key
    content = [{"type": "text", "text": json.dumps(context, ensure_ascii=False, allow_nan=False)}, *images]
    base = [{"role": "system", "content": prompt}, {"role": "user", "content": content}]
    recorded = audit_messages(base)
    audit = {"run_id": run_id, "round": rd, "step": step, "endpoint": endpoint,
             "status": "running", "attempts": []}
    if step in ("select", "rank"):
        audit["related_dialogues"] = getattr(args, "round_dialogues", [])
    feedback = None
    archive_previous = False
    if audit_path.is_file():
        previous = json.loads(audit_path.read_text(encoding="utf-8"))
        attempts = previous.get("attempts", [])
        if ((previous.get("run_id") == run_id or (independent_part and previous["status"] == "accepted"))
                and previous.get("endpoint") == endpoint and attempts and attempts[0]["request"]["model"] == args.api_model
                and attempts[0]["request"]["messages"][:2] == recorded):
            if previous["status"] == "accepted":
                try:
                    effective = checked_reply(response_content(attempts[-1]["response"]), step, validate)
                    if previous.get("effective_answer") != effective:
                        previous["effective_answer"] = effective
                        write_json(audit_path, previous)
                    return effective
                except ValueError as exc:
                    feedback = {"error": str(exc), "draft": None}
                    audit["initial_feedback"] = feedback
                    archive_previous = True
            elif previous["status"] == "failed":
                raise RuntimeError(f"Previous API task failed ({attempts[-1].get('error', 'unknown error')}); "
                                   f"use --resume {rd} to retry: {audit_path}")
            else:
                audit = previous
                if "error" not in attempts[-1]:
                    audit.setdefault("interrupted_requests", []).append(attempts.pop())
                feedback = next((a["feedback"] for a in reversed(attempts) if "feedback" in a),
                                audit.get("initial_feedback"))
        else:
            archive_previous = True
    if not api_key.strip() or api_key == DEFAULT_API_KEY:
        raise ValueError("Supply your provider key with --api-key or PWA_API_KEY")
    if archive_previous:
        archive_audit(audit_path)
    service = (endpoint, args.api_model)
    use_json_mode = service not in UNSUPPORTED_JSON_MODE and not audit.get("json_mode_unsupported")
    for attempt in range(len(audit["attempts"]) + 1, MAX_ATTEMPTS + 1):
        messages = list(base)
        if feedback:
            if feedback["draft"] is not None:
                messages.append({"role": "assistant", "content": feedback["draft"]})
            messages.append({"role": "user", "content": repair_prompt(feedback["error"], feedback["draft"] is None)})
        payload = {"model": args.api_model, "messages": messages, "stream": False}
        if use_json_mode:
            payload["response_format"] = {"type": "json_object"}
        record = {"request": {**payload, "messages": [*recorded, *messages[2:]]}}
        audit["attempts"].append(record)
        write_json(audit_path, audit)
        request = Request(endpoint, data=json.dumps(payload, ensure_ascii=False).encode(),
                          headers={"Content-Type": "application/json", "Accept": "application/json"}, method="POST")
        request.add_unredirected_header("Authorization", f"Bearer {api_key}")
        print(f"Round {rd} {step}: GPT request {attempt}/{MAX_ATTEMPTS}", flush=True)
        transport_error = permanent_error = False
        answer = None
        reply_text = None
        try:
            with urlopen(request, timeout=args.timeout) as reply:
                raw = reply.read().decode("utf-8", errors="replace")
        except HTTPError as exc:
            with exc:
                record["http_status"] = exc.code
                body = record["response"] = exc.read().decode("utf-8", errors="replace").replace(api_key, "[redacted]")
            error = f"HTTP {exc.code} from the API"
            if (use_json_mode and exc.code in (400, 422) and re.search(r"response[_ ]format|json[_ ]object", body, re.I)
                    and re.search(r"unsupported|not supported|does not support|unknown|unrecognized|not permitted|not allowed", body, re.I)):
                audit["json_mode_unsupported"] = True
                UNSUPPORTED_JSON_MODE.add(service)
                use_json_mode = False
                error += "; retrying without the unsupported JSON mode"
            else:
                transport_error = exc.code in (408, 409, 425, 429) or exc.code >= 500
                permanent_error = not transport_error
        except (URLError, TimeoutError, HTTPException, OSError) as exc:
            error = f"API transport failure: {type(exc).__name__}"
            transport_error = True
        else:
            try:
                record["response"] = raw
                response = json.loads(raw, parse_constant=reject_nonfinite, parse_float=finite_float)
                record["response"] = response
                reply_text = response_content(response)
                effective = checked_reply(reply_text, step, validate)
            except (ValueError, RecursionError) as exc:
                error = str(exc).replace(api_key, "[redacted]")
                # Attach a parseable draft for field errors. After a repeated error, restart from the
                # evidence and the specific correction instead of teaching the model the broken form.
                if reply_text is not None:
                    try:
                        answer = decode_answer(reply_text, step)
                    except (ValueError, RecursionError):
                        pass
                repeated = feedback is not None and feedback["error"] == error
                draft = (json.dumps(answer, ensure_ascii=False)
                         if answer is not None and not repeated and not isinstance(exc, RecursionError) else None)
                record["validation_error"] = error
                rejected = reply_text if reply_text is not None else raw
                digest = hashlib.sha256(rejected.encode("utf-8", errors="backslashreplace")).hexdigest()
                if repeated and feedback["draft"] is None:
                    last = next((a for a in reversed(audit["attempts"][:-1]) if "validation_error" in a), None)
                    if last and last.get("invalid_reply_digest") == digest:
                        permanent_error = True
                        error += "; identical invalid reply after a fresh correction"
                record["invalid_reply_digest"] = digest
                feedback = record["feedback"] = {"error": record["validation_error"], "draft": draft}
            else:
                audit.update(status="accepted", effective_answer=effective)
                write_json(audit_path, audit)
                return effective
        record["error"] = error
        if permanent_error or attempt >= MAX_ATTEMPTS:
            audit["status"] = "failed"
        write_json(audit_path, audit)
        print(f"Invalid request {attempt}: {error}", file=sys.stderr)
        if permanent_error:
            raise RuntimeError(f"{error}; see {audit_path}")
        if transport_error and attempt < MAX_ATTEMPTS:
            time.sleep(min(attempt, 5))
    raise RuntimeError(f"Round {rd}: {MAX_ATTEMPTS} unsuccessful GPT requests; see {audit_path}")


def add_api_options(parser):
    parser.add_argument("--cvg_thr", "--cvg-thr", type=float,
                        help="Failed-start fraction for nonconvergence (default 0.2); use <=0 for GPT assessment")
    parser.add_argument("--api-url", default=os.environ.get("PWA_API_URL", DEFAULT_API_URL))
    parser.add_argument("--api-key", default=os.environ.get("PWA_API_KEY", DEFAULT_API_KEY))
    parser.add_argument("--api-model", default=os.environ.get("PWA_API_MODEL", DEFAULT_API_MODEL))
    parser.add_argument("--timeout", type=float, default=180, help="API request timeout in seconds")
