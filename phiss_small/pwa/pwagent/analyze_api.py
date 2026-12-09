#!/usr/bin/env python3
"""Independent Chat Completions requests with atomic audit and checkpoint writes."""

import json
import math
import os
import sys
import tempfile
import time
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
MAX_INVALID = 10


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


def decode_answer(content):
    text = content.strip()
    if text.startswith("```json\n") and text.endswith("```"):
        text = text[8:-3].strip()
    try:
        answer = json.loads(text, parse_constant=reject_nonfinite, parse_float=finite_float)
        if not isinstance(answer, dict):
            raise ValueError("The reply must be one JSON object")
        return answer
    except json.JSONDecodeError as exc:
        if exc.msg == "Extra data":
            raise ValueError(f"Expected one JSON object. Unexpected trailing content at character "
                             f"{exc.pos + 1}: {text[exc.pos:exc.pos + 40]!r}") from exc
        raise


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
    last = audit["attempts"][-1]
    context = json.loads(last["request"]["messages"][1]["content"][0]["text"])
    if context.get("mode") == mode:
        if "effective_answer" in audit:
            return context, audit["effective_answer"]
        return context, decode_answer(response_content(last["response"]))


def ask(args, audit_path, run_id, rd, step, prompt, context, images, validate, *, independent_part=False):
    """Keep the provider response verbatim and return the validator's workflow decision."""
    endpoint = chat_endpoint(args.api_url)
    api_key = args.api_key
    content = [{"type": "text", "text": json.dumps(context, ensure_ascii=False, allow_nan=False)}, *images]
    base = [{"role": "system", "content": prompt}, {"role": "user", "content": content}]
    initial_request = {"model": args.api_model, "messages": base, "stream": False}
    audit = {"run_id": run_id, "round": rd, "step": step, "endpoint": endpoint,
             "status": "running", "attempts": []}
    correction = None
    previous_text = None
    archive_previous = False
    if audit_path.is_file():
        previous = json.loads(audit_path.read_text(encoding="utf-8"))
        attempts = previous.get("attempts", [])
        if ((previous.get("run_id") == run_id or (independent_part and previous["status"] == "accepted"))
                and previous.get("endpoint") == endpoint
                and attempts and attempts[0]["request"]["model"] == args.api_model
                and attempts[0]["request"]["messages"][:2] == base):
            if previous["status"] == "accepted":
                previous_text = response_content(attempts[-1]["response"])
                try:
                    return validate(decode_answer(previous_text))
                except (ValueError, TypeError) as exc:
                    correction = str(exc)
                    audit["previous_validation"] = {"text": previous_text, "error": correction}
                    archive_previous = True
            if previous["status"] == "failed":
                raise RuntimeError(f"Previous API task failed ({attempts[-1].get('error', 'unknown error')}); "
                                   f"use --resume {rd} to retry: {audit_path}")
            if previous["status"] == "running":
                # A request interrupted before receipt is not an invalid answer.
                audit = previous
                correction = audit.get("previous_validation", {}).get("error")
                previous_text = audit.get("previous_validation", {}).get("text")
                if "error" not in attempts[-1]:
                    audit.setdefault("interrupted_requests", []).append(attempts.pop())
                for prior in reversed(attempts):
                    if "validation_error" in prior:
                        correction = prior["validation_error"]
                        previous_text = prior.get("response_text")
                        break
        else:
            # A rewind or changed evidence starts a new conversation in this numbered slot.
            archive_previous = True
    if not api_key.strip() or api_key == DEFAULT_API_KEY:
        raise ValueError("Supply your provider key with --api-key or PWA_API_KEY")
    if archive_previous:
        archive_audit(audit_path)
    for attempt in range(len(audit["attempts"]) + 1, MAX_INVALID + 2):
        messages = list(base)
        if correction:
            if previous_text:
                messages.append({"role": "assistant", "content": previous_text})
            messages.append({"role": "user", "content": repair_prompt(correction)})
        payload = {**initial_request, "messages": messages}
        record = {"request": payload}
        audit["attempts"].append(record)
        write_json(audit_path, audit)
        request = Request(endpoint, data=json.dumps(payload, ensure_ascii=False).encode(),
                          headers={"Content-Type": "application/json", "Accept": "application/json"}, method="POST")
        request.add_unredirected_header("Authorization", f"Bearer {api_key}")
        print(f"Round {rd} {step}: GPT request {attempt}/{MAX_INVALID + 1}", flush=True)
        transport_error = False
        permanent_error = False
        try:
            with urlopen(request, timeout=args.timeout) as reply:
                raw = reply.read().decode("utf-8", errors="replace")
            record["response"] = raw
            response = json.loads(raw, parse_constant=reject_nonfinite, parse_float=finite_float)
            record["response"] = response
            answer = decode_answer(response_content(response))
            effective = validate(answer)
        except HTTPError as exc:
            with exc:
                record["http_status"] = exc.code
                record["response"] = exc.read().decode("utf-8", errors="replace").replace(api_key, "[redacted]")
            error = f"HTTP {exc.code} from the API"
            transport_error = exc.code in (408, 409, 425, 429) or exc.code >= 500
            permanent_error = not transport_error
        except (URLError, TimeoutError, HTTPException, OSError) as exc:
            error = f"API transport failure: {type(exc).__name__}"
            transport_error = True
        except (TypeError, ValueError) as exc:
            error = str(exc).replace(api_key, "[redacted]")
            correction = record["validation_error"] = error
            response = record.get("response")
            if isinstance(response, dict):
                choices = response.get("choices") or []
                if choices and isinstance(choices[0], dict):
                    value = choices[0].get("message")
                    previous_text = value.get("content") if isinstance(value, dict) else None
                    if not isinstance(previous_text, str):
                        previous_text = None
                    record["response_text"] = previous_text
        else:
            audit["status"] = "accepted"
            if effective != answer:
                audit["effective_answer"] = effective
            write_json(audit_path, audit)
            return effective
        record["error"] = error
        if permanent_error or attempt > MAX_INVALID:
            audit["status"] = "failed"
        write_json(audit_path, audit)
        print(f"Invalid request {attempt}: {error}", file=sys.stderr)
        if permanent_error:
            raise RuntimeError(f"{error}; inspect the audit before retrying: {audit_path}")
        if transport_error and attempt <= MAX_INVALID:
            time.sleep(min(attempt, 5))
    raise RuntimeError(f"Round {rd}: {MAX_INVALID + 1} invalid GPT requests; see {audit_path}")


def add_api_options(parser):
    parser.add_argument("--cvg_thr", "--cvg-thr", type=float,
                        help="Failed-start fraction for nonconvergence (default 0.2); use <=0 for GPT assessment")
    parser.add_argument("--api-url", default=os.environ.get("PWA_API_URL", DEFAULT_API_URL))
    parser.add_argument("--api-key", default=os.environ.get("PWA_API_KEY", DEFAULT_API_KEY))
    parser.add_argument("--api-model", default=os.environ.get("PWA_API_MODEL", DEFAULT_API_MODEL))
    parser.add_argument("--timeout", type=float, default=180, help="API request timeout in seconds")
