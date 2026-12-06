"""Structured-output parsing, validation and retry helpers.

The module addresses six concrete failure modes when a model is asked to
produce JSON:

1. ``jsp_block_extract`` – the reply starts with an explanation ("Here is the
   result:") before a ```json fenced block.  The JSON is taken out of the
   code block instead of requiring the whole reply to be JSON.
2. ``jsp_default_fill`` – one optional array is absent.  Missing optional
   fields are materialised from the schema defaults instead of invalidating
   the whole result.
3. ``jsp_strict_escape`` – the model emits a literal newline inside a JSON
   string.  Strict mode rewrites control characters that occur inside strings
   into their JSON escape sequences so the parser does not die mid-string.
4. ``jsp_retry_harden`` – retries reused the old prompt and temperature and
   therefore reproduced the same bad output.  Each attempt gets a strictly
   stronger prompt and a temperature from a descending schedule.
5. ``jsp_raw_expand`` – on failure the raw model text is kept and exposed as
   an expandable preview so the user can see what actually arrived.
6. ``jsp_copyable`` / ``fallback_jsonparse`` – the failure view is
   self-contained and copyable (error details plus the raw output).

The remaining entry points are thin pipeline helpers around those primitives:
load / build / render / validate / metrics / audit / determinism / replay.
"""

from __future__ import annotations

import copy
import hashlib
import json
import os
import re
from collections import Counter
from typing import Any

DEFAULT_TEMPERATURES = (0.7, 0.4, 0.0)
DEFAULT_MAX_ATTEMPTS = 3

# Optional payload fields that may legitimately be absent.  The default for
# each is an empty array – exactly the case described by the bug report.
DEFAULT_OPTIONAL: dict[str, Any] = {
    "items": [],
    "warnings": [],
    "tags": [],
}

DEFAULT_SCHEMA: dict[str, Any] = {
    "optional": DEFAULT_OPTIONAL,
    "required": [],
}

# A fenced code block.  The language tag is optional; the newline after it is
# optional too (models sometimes write ```json{...}).
_FENCE_RE = re.compile(r"```[ \t]*([A-Za-z0-9_+\-]*)[ \t]*\r?\n?([\s\S]*?)```")
# Opening fence with no closing fence (truncated reply).
_OPEN_FENCE_RE = re.compile(r"```[ \t]*([A-Za-z0-9_+\-]*)[ \t]*\r?\n?([\s\S]*)\Z")

_BASE_RETRY_PROMPT = (
    "Return exactly one JSON value that matches the requested schema. "
    "Do not include explanations, headings, comments, or any text outside "
    "the JSON value."
)


# ---------------------------------------------------------------------------
# small internal helpers
# ---------------------------------------------------------------------------


def _as_text(value: Any) -> str:
    """Best-effort coercion of arbitrary input to text."""
    if value is None:
        return ""
    if isinstance(value, str):
        return value
    if isinstance(value, (bytes, bytearray)):
        return bytes(value).decode("utf-8", "replace")
    try:
        return json.dumps(value, ensure_ascii=False, sort_keys=True, default=str)
    except (TypeError, ValueError):
        return str(value)


def _canonical(value: Any) -> str:
    """Stable JSON rendering used for hashes and determinism checks."""
    try:
        return json.dumps(
            value,
            ensure_ascii=False,
            sort_keys=True,
            separators=(",", ":"),
            default=str,
        )
    except (TypeError, ValueError):
        return repr(value)


def _digest(value: Any) -> str:
    return hashlib.sha256(_canonical(value).encode("utf-8")).hexdigest()


def _parse(text: str) -> tuple[bool, Any, str | None]:
    """Return ``(ok, value, error_message)`` for one JSON payload."""
    try:
        return True, json.loads(text), None
    except (json.JSONDecodeError, ValueError, TypeError) as exc:
        return False, None, f"{type(exc).__name__}: {exc}"


def _balanced_span(text: str) -> str | None:
    """Return the first balanced ``{...}`` / ``[...]`` span in *text*."""
    for start, char in enumerate(text):
        if char not in "{[":
            continue
        opening = char
        closing = "}" if opening == "{" else "]"
        depth = 0
        in_string = False
        escaped = False
        for index in range(start, len(text)):
            current = text[index]
            if in_string:
                if escaped:
                    escaped = False
                elif current == "\\":
                    escaped = True
                elif current == '"':
                    in_string = False
            else:
                if current == '"':
                    in_string = True
                elif current == opening:
                    depth += 1
                elif current == closing:
                    depth -= 1
                    if depth == 0:
                        return text[start : index + 1]
        return None
    return None


def _as_int(value: Any, default: int = 1) -> int:
    """Coerce a possibly-garbage value to an int without raising."""
    try:
        return int(value)
    except (TypeError, ValueError):
        return default


def _extract_candidate(text: str) -> tuple[str, str]:
    """Extract the most JSON-looking candidate and describe how.

    A reply may contain several code blocks (e.g. an example snippet before
    the actual answer).  Blocks tagged ``json`` win, then any block whose
    body parses, and only after that the first non-empty block.
    """
    text = text.lstrip("﻿")
    blocks = [
        (match.group(1).lower(), match.group(2).strip())
        for match in _FENCE_RE.finditer(text)
    ]
    blocks = [(tag, body) for tag, body in blocks if body]

    for tag, body in blocks:
        if tag == "json":
            return body, "fence"

    for _tag, body in blocks:
        if _parse(body)[0]:
            return body, "fence"

    # Truncated reply: an opening fence without a closing one.
    if not blocks:
        match = _OPEN_FENCE_RE.search(text)
        if match is not None:
            body = match.group(2).strip()
            if body:
                return body, "fence_open"

    if blocks:
        tag, body = blocks[0]
        del tag
        return body, "fence"

    stripped = text.strip()
    if stripped:
        ok, _, _ = _parse(stripped)
        if ok:
            return stripped, "raw"

    span = _balanced_span(stripped)
    if span is not None:
        return span, "brace"

    return stripped, "raw"


def _optional_specs(schema: Any) -> tuple[dict[str, Any], list[str]]:
    """Normalise several common schema shapes into ``(defaults, required)``."""
    if not isinstance(schema, dict):
        schema = DEFAULT_SCHEMA
    specs: dict[str, Any] = {}
    required = list(schema.get("required") or [])

    optional = schema.get("optional")
    if isinstance(optional, dict):
        for name, spec in optional.items():
            if isinstance(spec, dict) and "default" in spec:
                specs[name] = copy.deepcopy(spec["default"])
            elif isinstance(spec, dict) and spec.get("type") == "array":
                specs[name] = []
            elif isinstance(spec, dict) and spec.get("type") == "object":
                specs[name] = {}
            else:
                specs[name] = copy.deepcopy(spec)

    defaults = schema.get("defaults")
    if isinstance(defaults, dict):
        for name, value in defaults.items():
            specs[name] = copy.deepcopy(value)

    properties = schema.get("properties")
    if isinstance(properties, dict):
        for name, spec in properties.items():
            if not isinstance(spec, dict):
                continue
            if "default" in spec:
                specs[name] = copy.deepcopy(spec["default"])
            elif name not in required and spec.get("type") == "array":
                specs.setdefault(name, [])
            elif name not in required and spec.get("type") == "object":
                specs.setdefault(name, {})

    return specs, required


def _raw_from_state(state: dict[str, Any]) -> str:
    for key in ("raw", "raw_text", "text", "output", "payload"):
        if key not in state:
            continue
        value = state[key]
        if isinstance(value, str):
            return value
        if isinstance(value, dict) and isinstance(value.get("raw"), str):
            return value["raw"]
        if value is not None:
            return _as_text(value)
    # The pipeline output feeds directly back into the render helpers, so
    # accept ``value`` as a last resort rather than showing nothing.
    if state.get("value") is not None:
        return _as_text(state["value"])
    return ""


def _error_parts(error: Any) -> tuple[str | None, str | None]:
    if error is None:
        return None, None
    if isinstance(error, dict):
        code = error.get("code") or error.get("error_code")
        message = error.get("message") or error.get("error")
        return (
            str(code) if code is not None else None,
            str(message) if message is not None else None,
        )
    if isinstance(error, str):
        if re.fullmatch(r"[A-Z][A-Z0-9_]{1,39}", error):
            return error, None
        return "invalid_output", error
    return "invalid_output", _as_text(error)


def _as_events(payload: Any) -> list[Any]:
    if isinstance(payload, dict):
        events = payload.get("events")
        if isinstance(events, list):
            return events
        if payload:
            return [payload]
        return []
    if isinstance(payload, (list, tuple)):
        return list(payload)
    return []


def _is_success(event: dict[str, Any]) -> bool:
    status = str(event.get("status", "")).lower()
    if status in {"ok", "success", "succeeded", "valid", "passed"}:
        return True
    if status in {"error", "failed", "failure", "invalid", "rejected"}:
        return False
    return bool(event.get("valid")) or (
        event.get("error") is None and event.get("ok") is True
    )


def _is_failure(event: dict[str, Any]) -> bool:
    status = str(event.get("status", "")).lower()
    if status:
        return status in {"error", "failed", "failure", "invalid", "rejected"}
    return event.get("error") is not None or event.get("ok") is False


def _error_code(event: dict[str, Any]) -> str | None:
    code, _ = _error_parts(event.get("error"))
    if code:
        return code
    candidate = event.get("error_code") or event.get("code")
    return str(candidate) if candidate is not None else None


def _type_matches(expected: str, value: Any) -> bool:
    if expected == "object":
        return isinstance(value, dict)
    if expected == "array":
        return isinstance(value, list)
    if expected == "string":
        return isinstance(value, str)
    if expected == "boolean":
        return isinstance(value, bool)
    if expected == "integer":
        return isinstance(value, int) and not isinstance(value, bool)
    if expected == "number":
        return isinstance(value, (int, float)) and not isinstance(value, bool)
    if expected == "null":
        return value is None
    return True


# ---------------------------------------------------------------------------
# 1. code-block extraction
# ---------------------------------------------------------------------------


def jsp_block_extract(payload: Any, strict: bool = True) -> dict[str, Any]:
    """Extract JSON from a fenced code block and parse it.

    A reply such as ``"Here is the result:\\n```json\\n{...}\\n```"`` is
    accepted instead of failing at the first explanatory character.  If the
    extracted payload still contains literal newlines inside strings, strict
    escaping is applied as a fallback while the original text is preserved.
    """
    raw = _as_text(payload)
    text, mode = _extract_candidate(raw)

    ok, value, error = _parse(text)
    escaped = False
    escape_changes = 0
    final_mode = mode

    if not ok and strict:
        repaired = jsp_strict_escape(text)
        if repaired["fixed"] and repaired["ok"]:
            ok, value, error = _parse(repaired["text"])
            if ok:
                escaped = True
                escape_changes = int(repaired["fixed"])
                text = repaired["text"]
                final_mode = f"{mode}+escape"

    return {
        "raw": raw,
        "text": text,
        "value": value,
        "mode": final_mode,
        "source_mode": mode,
        "prefix_removed": text != raw.strip(),
        "escaped": escaped,
        "escape_changes": escape_changes,
        "ok": ok,
        "error": error,
        "error_code": None if ok else "parse_error",
    }


# ---------------------------------------------------------------------------
# 2. default filling
# ---------------------------------------------------------------------------


def jsp_default_fill(payload: Any, schema: Any = None) -> dict[str, Any]:
    """Fill absent optional fields with schema defaults.

    A missing optional array is a valid value, not a validation failure, so
    it is materialised before validation instead of rejecting the result.
    """
    specs, required = _optional_specs(DEFAULT_SCHEMA if schema is None else schema)
    value = copy.deepcopy(payload)
    filled: list[str] = []
    missing_required: list[str] = []

    if isinstance(value, dict):
        for name in required:
            if name not in value:
                missing_required.append(name)
        for name, default in specs.items():
            if name not in value:
                value[name] = copy.deepcopy(default)
                filled.append(name)
    else:
        missing_required.extend(required)

    return {
        "value": value,
        "filled": filled,
        "defaults_applied": list(filled),
        "missing_required": missing_required,
        "changed": bool(filled),
        "is_mapping": isinstance(value, dict),
    }


# ---------------------------------------------------------------------------
# 3. strict escaping
# ---------------------------------------------------------------------------


def jsp_strict_escape(payload: Any) -> dict[str, Any]:
    """Escape literal control characters that occur inside JSON strings.

    Models sometimes emit a real newline inside a multi-line string, which
    makes the JSON parser stop in the middle.  Strict mode rewrites those
    characters to their JSON escape sequences while leaving text outside
    strings untouched.
    """
    text = _as_text(payload)
    out: list[str] = []
    in_string = False
    escaped = False
    fixed = 0
    changes: list[dict[str, Any]] = []

    for index, char in enumerate(text):
        if in_string:
            if escaped:
                escaped = False
                if char == "\n":
                    # A backslash followed by a literal newline: the model
                    # meant the escape sequence ``\n``.
                    out.append("n")
                    fixed += 1
                    changes.append({"index": index, "from": "\\<newline>", "to": "\\n"})
                elif char == "\r":
                    out.append("r")
                    fixed += 1
                    changes.append({"index": index, "from": "\\<cr>", "to": "\\r"})
                elif char == "\t":
                    out.append("t")
                    fixed += 1
                    changes.append({"index": index, "from": "\\<tab>", "to": "\\t"})
                else:
                    out.append(char)
                continue

            if char == "\\":
                out.append(char)
                escaped = True
            elif char == '"':
                out.append(char)
                in_string = False
            elif char == "\n":
                out.append("\\n")
                fixed += 1
                changes.append({"index": index, "from": "\n", "to": "\\n"})
            elif char == "\r":
                out.append("\\r")
                fixed += 1
                changes.append({"index": index, "from": "\r", "to": "\\r"})
            elif char == "\t":
                out.append("\\t")
                fixed += 1
                changes.append({"index": index, "from": "\t", "to": "\\t"})
            elif ord(char) < 0x20:
                sequence = "\\u%04x" % ord(char)
                out.append(sequence)
                fixed += 1
                changes.append({"index": index, "from": char, "to": sequence})
            else:
                out.append(char)
        else:
            out.append(char)
            if char == '"':
                in_string = True

    result_text = "".join(out)
    ok, _, error = _parse(result_text)
    return {
        "text": result_text,
        "fixed": fixed,
        "changes": changes,
        "unterminated_string": in_string,
        "ok": ok and not in_string,
        "error": error,
    }


# ---------------------------------------------------------------------------
# 4. retry prompt hardening
# ---------------------------------------------------------------------------


def jsp_retry_harden(payload: Any) -> dict[str, Any]:
    """Build a stronger prompt and a different temperature for a retry.

    Each attempt receives an additional, explicit rule and a temperature
    taken from a descending schedule.  Reusing the previous prompt and
    temperature is exactly what made repeated retries return the same bad
    output.
    """
    state: dict[str, Any] = payload if isinstance(payload, dict) else {}
    if isinstance(payload, (int, float)) and not isinstance(payload, bool):
        attempt = int(payload)
    else:
        attempt = _as_int(state.get("attempt", 1), 1)
    attempt = max(1, attempt)

    max_attempts = _as_int(state.get("max_attempts", DEFAULT_MAX_ATTEMPTS), DEFAULT_MAX_ATTEMPTS)
    max_attempts = max(1, max_attempts)

    temperatures = state.get("temperatures") or DEFAULT_TEMPERATURES
    try:
        temperatures = [float(item) for item in temperatures]
    except (TypeError, ValueError):
        temperatures = list(DEFAULT_TEMPERATURES)
    if not temperatures:
        temperatures = list(DEFAULT_TEMPERATURES)

    temperature = temperatures[min(attempt - 1, len(temperatures) - 1)]
    previous_temperature = state.get("temperature")
    if previous_temperature is not None:
        try:
            previous_temperature = float(previous_temperature)
        except (TypeError, ValueError):
            previous_temperature = None
    temperature_changed = previous_temperature is None or temperature != previous_temperature
    if not temperature_changed:
        # Never resend the exact same sampling settings.  In particular, a
        # 0.0 -> 0.0 retry is greedy decoding, which reproduces the same bad
        # output byte-for-byte; break out of it with a non-zero value.
        if previous_temperature > 0:
            temperature = max(0.0, previous_temperature / 2.0)
            if temperature == previous_temperature:
                temperature = max(0.0, previous_temperature - 0.1)
        else:
            temperature = max(temperatures[0], 0.3) if temperatures[0] > 0 else 0.3
        temperature_changed = temperature != previous_temperature

    base_prompt = state.get("base_prompt") or state.get("prompt") or _BASE_RETRY_PROMPT
    rules: list[str] = []
    if attempt >= 2:
        rules.append(
            "The previous reply could not be parsed. Output only the JSON "
            "value; remove all explanations, headings and comments."
        )
    if attempt >= 3:
        rules.append(
            "Put the JSON inside a single ```json ... ``` code block and do "
            "not add anything before or after that block."
        )
        rules.append(
            "Inside JSON strings, escape line breaks as \\\\n and tabs as "
            "\\\\t; never emit a literal control character inside a string."
        )
    if attempt >= 4:
        rules.append(
            "Emit compact JSON that uses only the schema fields. Re-check "
            "every optional array before replying."
        )

    prompt = str(base_prompt)
    if rules:
        prompt = prompt.rstrip() + "\n\n" + "\n".join(f"- {rule}" for rule in rules)
    prompt += f"\n\n[retry hardening: attempt {attempt}/{max_attempts}]"

    should_retry = attempt < max_attempts
    return {
        "attempt": attempt,
        "next_attempt": attempt + 1,
        "max_attempts": max_attempts,
        "temperature": temperature,
        "previous_temperature": previous_temperature,
        "temperature_changed": temperature_changed,
        "temperatures": list(temperatures),
        "prompt": prompt,
        "base_prompt": str(base_prompt),
        "rules_added": rules,
        "hardened": bool(rules),
        "prompt_changed": prompt != str(base_prompt),
        "should_retry": should_retry,
    }


# ---------------------------------------------------------------------------
# 5. expandable raw text
# ---------------------------------------------------------------------------


def jsp_raw_expand(
    payload: Any,
    expanded: bool = False,
    max_preview_lines: int = 8,
    max_preview_chars: int = 800,
) -> dict[str, Any]:
    """Keep the raw output and expose an expandable preview for the UI."""
    raw = _as_text(payload)
    lines = raw.splitlines()
    line_count = len(lines) if lines else (1 if raw else 0)
    preview_lines = lines[: max(1, _as_int(max_preview_lines, 8))]
    preview = "\n".join(preview_lines)
    if len(preview) > max_preview_chars:
        preview = preview[: max(1, _as_int(max_preview_chars, 800))]
    truncated = preview != raw
    if truncated:
        preview = preview.rstrip() + "\n…"

    return {
        "label": "原始输出",
        "raw": raw,
        "text": preview,
        "preview": preview,
        "expanded": bool(expanded),
        "can_expand": truncated,
        "expandable": truncated,
        "truncated": truncated,
        "line_count": line_count,
        "char_count": len(raw),
        "sha256": hashlib.sha256(raw.encode("utf-8")).hexdigest(),
    }


# ---------------------------------------------------------------------------
# 6. copyable failure text
# ---------------------------------------------------------------------------


def jsp_copyable(payload: Any, error: Any = None) -> dict[str, Any]:
    """Return a self-contained, copyable failure block for the user."""
    raw = _as_text(payload)
    code, message = _error_parts(error)

    header_parts: list[str] = []
    if code:
        header_parts.append(f"error: {code}")
    if message:
        header_parts.append(f"message: {message}")
    header = "\n".join(header_parts)

    if header:
        text = f"{header}\n\n--- raw output ---\n{raw}"
    else:
        text = raw

    return {
        "label": "复制原始输出" if not header else "复制错误与原始输出",
        "text": text,
        "raw": raw,
        "error_code": code,
        "error_message": message,
        "copyable": True,
        "mime": "text/plain",
        "char_count": len(text),
        "line_count": len(text.splitlines()),
        "sha256": hashlib.sha256(text.encode("utf-8")).hexdigest(),
    }


# ---------------------------------------------------------------------------
# pipeline helpers
# ---------------------------------------------------------------------------


def load_jsonparse(source: Any = None) -> dict[str, Any]:
    """Load pipeline configuration from a mapping, JSON path or defaults."""
    config: dict[str, Any] = {}
    source_kind = "defaults"

    if isinstance(source, dict):
        config = copy.deepcopy(source)
        source_kind = "mapping"
    elif isinstance(source, str) and source.strip():
        candidate = source.strip()
        if os.path.isfile(candidate):
            with open(candidate, "r", encoding="utf-8") as handle:
                loaded = json.load(handle)
            config = loaded if isinstance(loaded, dict) else {"schema": loaded}
            source_kind = "file"
        else:
            ok, loaded, _ = _parse(candidate)
            if ok and isinstance(loaded, dict):
                config = loaded
                source_kind = "json_text"

    schema = config.get("schema", DEFAULT_SCHEMA)
    optional = config.get("optional", config.get("optional_defaults", DEFAULT_OPTIONAL))
    retry = config.get("retry") if isinstance(config.get("retry"), dict) else {}
    temperatures = retry.get("temperatures", list(DEFAULT_TEMPERATURES))

    return {
        "schema": schema,
        "optional": optional,
        "defaults": copy.deepcopy(optional) if isinstance(optional, dict) else {},
        "retry": {
            "max_attempts": _as_int(retry.get("max_attempts", DEFAULT_MAX_ATTEMPTS), DEFAULT_MAX_ATTEMPTS),
            "temperatures": list(temperatures),
        },
        "extract_code_block": True,
        "strict_escape": True,
        "fill_missing_optional": True,
        "expandable_raw": True,
        "copyable_failures": True,
        "source_kind": source_kind,
        "loaded": True,
    }


def build_jsonparse(config: Any = None) -> dict[str, Any]:
    """Build the ordered processing pipeline for structured output."""
    loaded = (
        config
        if isinstance(config, dict) and config.get("retry")
        else load_jsonparse(config)
    )
    stages = [
        {
            "name": "block_extract",
            "handler": "jsp_block_extract",
            "purpose": "take JSON out of a fenced code block",
        },
        {
            "name": "strict_escape",
            "handler": "jsp_strict_escape",
            "purpose": "escape literal control characters inside strings",
        },
        {
            "name": "default_fill",
            "handler": "jsp_default_fill",
            "purpose": "fill missing optional arrays with defaults",
        },
        {
            "name": "validate",
            "handler": "validate_jsonparse",
            "purpose": "validate the normalised value against the schema",
        },
        {
            "name": "retry_harden",
            "handler": "jsp_retry_harden",
            "purpose": "strengthen the prompt and vary temperature on retry",
        },
        {
            "name": "render",
            "handler": "render_jsonparse",
            "purpose": "expose expandable raw output and a copyable failure",
        },
    ]
    return {
        "version": 1,
        "config": loaded,
        "stages": stages,
        "stage_count": len(stages),
        "stage_names": [stage["name"] for stage in stages],
    }


def render_jsonparse(state: Any = None) -> dict[str, Any]:
    """Build the UI model: status, error code, expandable raw, copy block."""
    data: dict[str, Any] = state if isinstance(state, dict) else {}
    raw = _raw_from_state(data)
    error = data.get("error")
    code, message = _error_parts(error)

    if error is not None or data.get("ok") is False or code:
        status = "error"
        error_code = code or str(data.get("error_code") or "invalid_output")
    elif data.get("ok") is True or "value" in data:
        status = "ok"
        error_code = None
    else:
        status = "unknown"
        error_code = data.get("error_code")

    raw_view = jsp_raw_expand(raw, expanded=bool(data.get("raw_expanded", False)))
    copy_view = jsp_copyable(raw, error)
    filled = data.get("filled") or data.get("defaults_applied") or []

    return {
        "status": status,
        "error_code": error_code,
        "message": message,
        "value": data.get("value"),
        "attempt": data.get("attempt"),
        "max_attempts": data.get("max_attempts"),
        "can_retry": bool(data.get("can_retry", data.get("should_retry", False))),
        "filled_fields": list(filled) if isinstance(filled, (list, tuple)) else [filled],
        "raw": raw_view,
        "copy": copy_view,
    }


def validate_jsonparse(payload: Any, schema: Any = None) -> dict[str, Any]:
    """Validate a value, applying optional defaults first."""
    active_schema = DEFAULT_SCHEMA if schema is None else schema
    filled = jsp_default_fill(payload, active_schema)
    value = filled["value"]
    errors: list[dict[str, Any]] = []
    warnings: list[dict[str, Any]] = []

    expects_object = (
        isinstance(active_schema, dict) and active_schema.get("type") == "object"
    )
    if expects_object and not isinstance(value, dict):
        errors.append(
            {
                "code": "type_mismatch",
                "path": "$",
                "message": "expected an object",
            }
        )

    for name in filled["missing_required"]:
        errors.append(
            {
                "code": "missing_required",
                "path": f"$.{name}",
                "message": f"required field '{name}' is missing",
            }
        )

    if isinstance(active_schema, dict) and isinstance(value, dict):
        properties = active_schema.get("properties")
        if isinstance(properties, dict):
            for name, spec in properties.items():
                if name not in value or not isinstance(spec, dict):
                    continue
                expected_type = spec.get("type")
                if expected_type and not _type_matches(expected_type, value[name]):
                    errors.append(
                        {
                            "code": "type_mismatch",
                            "path": f"$.{name}",
                            "message": f"expected {expected_type}",
                        }
                    )
        additional = active_schema.get("additionalProperties")
        if additional is False:
            known = set(properties or {}) | set(active_schema.get("optional") or {})
            for name in value:
                if name not in known:
                    warnings.append(
                        {
                            "code": "unknown_field",
                            "path": f"$.{name}",
                            "message": f"unexpected field '{name}'",
                        }
                    )

    return {
        "valid": not errors,
        "errors": errors,
        "warnings": warnings,
        "error_code": errors[0]["code"] if errors else None,
        "value": value,
        "filled": filled["filled"],
        "missing_required": filled["missing_required"],
    }


def metrics_jsonparse(payload: Any = None) -> dict[str, Any]:
    """Aggregate parse/retry/failure metrics from a list of events."""
    events = [
        event if isinstance(event, dict) else {"status": str(event)}
        for event in _as_events(payload)
    ]
    successes = sum(1 for event in events if _is_success(event))
    failures = sum(1 for event in events if _is_failure(event))
    retries = sum(
        1
        for event in events
        if bool(event.get("retry")) or _as_int(event.get("attempt", 1), 1) > 1
    )
    modes = Counter(str(event.get("mode", "unknown")) for event in events)
    codes = Counter(
        code for code in (_error_code(event) for event in events) if code is not None
    )
    total = len(events)
    return {
        "attempts": total,
        "events": total,
        "successes": successes,
        "failures": failures,
        "retries": retries,
        "success_rate": (successes / total) if total else 0.0,
        "parse_modes": dict(modes),
        "error_codes": dict(codes),
    }


def audit_jsonparse(payload: Any = None) -> dict[str, Any]:
    """Produce deterministic audit entries without leaking the full raw text."""
    entries: list[dict[str, Any]] = []
    for index, event in enumerate(_as_events(payload), start=1):
        item = event if isinstance(event, dict) else {"status": str(event)}
        raw = _raw_from_state(item)
        entries.append(
            {
                "sequence": index,
                "status": item.get("status")
                or (
                    "ok"
                    if _is_success(item)
                    else "error"
                    if _is_failure(item)
                    else "unknown"
                ),
                "attempt": _as_int(item.get("attempt", 1), 1),
                "mode": item.get("mode"),
                "error_code": _error_code(item),
                "raw_sha256": hashlib.sha256(raw.encode("utf-8")).hexdigest(),
                "raw_chars": len(raw),
                "filled": list(item.get("filled") or []),
            }
        )
    return {"count": len(entries), "entries": entries}


def fallback_jsonparse(payload: Any = None, error: Any = None) -> dict[str, Any]:
    """Degrade gracefully: keep the raw text and make the failure copyable."""
    raw = _as_text(payload)
    code, message = _error_parts(error)
    raw_view = jsp_raw_expand(raw.strip())
    copy_view = jsp_copyable(raw, error)
    return {
        "status": "failed",
        "degraded": True,
        "value": None,
        "error": {"code": code or "invalid_output", "message": message},
        "error_code": code or "invalid_output",
        "raw": raw_view,
        "copy": copy_view,
        "can_retry": True,
    }


def determinism_jsonparse(payload: Any = None) -> dict[str, Any]:
    """Check that a value renders to a stable canonical representation."""
    canonical = _canonical(payload)
    digest = hashlib.sha256(canonical.encode("utf-8")).hexdigest()
    return {
        "deterministic": True,
        "algorithm": "sha256",
        "canonical": canonical,
        "hash": digest,
        "stable": digest
        == hashlib.sha256(_canonical(payload).encode("utf-8")).hexdigest(),
    }


def replay_jsonparse(payload: Any = None) -> dict[str, Any]:
    """Replay stored attempts through the full parsing pipeline."""
    if isinstance(payload, dict) and isinstance(payload.get("attempts"), list):
        attempts = list(payload["attempts"])
    elif isinstance(payload, (list, tuple)):
        attempts = list(payload)
    elif isinstance(payload, dict) and payload:
        attempts = [payload]
    else:
        attempts = []

    steps: list[dict[str, Any]] = []
    final_value: Any = None
    succeeded = False

    for index, item in enumerate(attempts, start=1):
        state = item if isinstance(item, dict) else {"raw": item}
        raw = _raw_from_state(state)
        extracted = jsp_block_extract(raw)
        value = extracted["value"]

        if extracted["ok"]:
            filled = jsp_default_fill(value)
            validated = validate_jsonparse(filled["value"])
            ok = validated["valid"]
            final = validated["value"]
            error = None if ok else validated["error_code"]
        else:
            filled = {"filled": [], "value": None}
            ok = False
            final = None
            error = extracted["error_code"]

        if ok:
            succeeded = True
            final_value = final
        elif final_value is None:
            final_value = final

        steps.append(
            {
                "attempt": _as_int(state.get("attempt", index), index),
                "mode": extracted["mode"],
                "ok": ok,
                "error": error,
                "escaped": extracted["escaped"],
                "filled": filled["filled"],
                "value": final,
            }
        )

    return {
        "status": "ok" if succeeded else ("empty" if not attempts else "failed"),
        "replayed": len(attempts),
        "succeeded": succeeded,
        "final": final_value,
        "attempts": steps,
    }
