"""
OpenAI-compatible tools / tool_calls helpers for IDE assistant proxies.

Cline, Cursor, and similar clients send `tools` + `tool_choice` and expect
assistant `tool_calls` (JSON and SSE) to round-trip unchanged. The IDE executes
tools; this server only forwards.
"""
from __future__ import annotations

import hashlib
import json
import os
import re
from typing import Any, Dict, List, Optional, Sequence, Tuple



IDE_TOOL_NUDGE_TEXT = (
    "You are connected to an IDE coding agent with tools (read/list/search/edit files, "
    "run commands, etc.). When the user refers to code in the workspace, call the "
    "provided tools to inspect it yourself. Do not ask the user to paste code that "
    "tools can read. After tool results arrive, continue the task."
)


# Body fields the proxy owns. Everything else the client sends is forwarded.
_OWNED_BODY_FIELDS = frozenset(
    {
        "model",
        "messages",
        "temperature",
        "max_tokens",
        "max_completion_tokens",
        "stream",
        "user",
        "conversation_id",
        "session_id",
    }
)

_CONTEXT_ERROR_RE = re.compile(
    r"context length|maximum context|context window|context_length|"
    r"too many tokens|token limit|max[_ ]tokens\s+(?:exceed|must|cannot|is too|limit)|"
    r"prompt is too long|exceeds the (?:model'?s )?maximum|input is too long|"
    r"requested \d+ tokens|reduce the length",
    re.IGNORECASE,
)

_PYDANTIC_INPUT_ECHO_RE = re.compile(r",\s*'input'\s*:\s*\{.*\}", re.DOTALL)

_TOOL_UNSUPPORTED_RE = re.compile(
    r"tool use has not been enabled|"
    r"tool(?:s| choice| calling| use)? .*not supported|"
    r"requires --enable-auto-tool-choice|"
    r"--tool-call-parser to be set",
    re.IGNORECASE,
)

_MAX_CONTEXT_LEN_RE = re.compile(
    r"(?:maximum context length (?:is|of)\s*(\d+)\s*tokens|"
    r"context window (?:is|of)\s*(\d+)\s*tokens|"
    r"max_model_len\s*[=:]\s*(\d+))",
    re.IGNORECASE,
)

_MSG_AND_COMPLETION_TOKENS_RE = re.compile(
    r"(?:\((\d+)\s+in the messages,\s*(\d+)\s+in the completion\)|"
    r"(\d+)\s+tokens from the input messages and\s+(\d+)\s+tokens for the completion)",
    re.IGNORECASE,
)

_PROMPT_TOKENS_ONLY_RE = re.compile(
    r"(?:request has\s+(\d+)\s+input tokens|"
    r"messages resulted in\s+(\d+)\s+tokens|"
    r"\((\d+)\s+in the messages\b|"
    r"prompt[_ ]tokens\s*[:=]\s*(\d+))",
    re.IGNORECASE,
)

# Learned upstream context window per backend endpoint (e.g. when NIM/vLLM/SGLang
# serves a 32768-token model while the proxy defaults CONTEXT_WINDOW to 1M).
_BACKEND_CONTEXT_LIMITS: Dict[str, int] = {}

# Learned backends that reject native OpenAI `tools` (e.g. catalog NIM images
# where tool calling is disabled in the baked profile).
_BACKEND_TOOL_UNSUPPORTED: set[str] = set()


def record_backend_tool_unsupported(backend_key: str) -> None:
    """Remember that `backend_key` rejects native OpenAI `tools` parameters."""
    key = (backend_key or "").strip().rstrip("/")
    if key:
        _BACKEND_TOOL_UNSUPPORTED.add(key)


def is_backend_tool_unsupported(backend_key: str) -> bool:
    """True when `backend_key` is known to reject native OpenAI `tools`."""
    key = (backend_key or "").strip().rstrip("/")
    return bool(key and key in _BACKEND_TOOL_UNSUPPORTED)


def clear_backend_tool_unsupported() -> None:
    """Clear learned tool-unsupported backends (used in tests)."""
    _BACKEND_TOOL_UNSUPPORTED.clear()


def record_backend_context_limit(backend_key: str, max_context: int) -> None:
    """Remember an upstream endpoint's actual maximum context length."""
    key = (backend_key or "").strip().rstrip("/")
    if key and int(max_context) > 0:
        _BACKEND_CONTEXT_LIMITS[key] = int(max_context)


def get_backend_context_limit(backend_key: str) -> Optional[int]:
    """Return the learned maximum context length for `backend_key`, if any."""
    key = (backend_key or "").strip().rstrip("/")
    return _BACKEND_CONTEXT_LIMITS.get(key) if key else None


def clear_backend_context_limits() -> None:
    """Clear learned upstream context limits (used in tests)."""
    _BACKEND_CONTEXT_LIMITS.clear()


def estimate_request_tokens(
    messages: Optional[Sequence[Dict[str, Any]]] = None,
    extra: Optional[Dict[str, Any]] = None,
) -> int:
    """Conservative token estimate for messages + tool definitions."""
    total_chars = 0
    for m in messages or []:
        if not isinstance(m, dict):
            continue
        for field_name in ("content", "reasoning_content", "tool_calls", "function_call"):
            val = m.get(field_name)
            if val is None:
                continue
            if isinstance(val, str):
                total_chars += len(val)
            else:
                try:
                    total_chars += len(json.dumps(val, ensure_ascii=False))
                except (TypeError, ValueError):
                    total_chars += len(str(val))
        total_chars += 16  # per-message chat template overhead
    if isinstance(extra, dict) and extra.get("tools"):
        try:
            total_chars += len(json.dumps(extra["tools"], ensure_ascii=False))
        except (TypeError, ValueError):
            total_chars += len(str(extra["tools"]))
    return max(1, total_chars // 4) + 32


def clamp_max_tokens_for_backend(
    backend_key: str,
    max_tokens: int,
    messages: Optional[Sequence[Dict[str, Any]]] = None,
    extra: Optional[Dict[str, Any]] = None,
    *,
    safety_margin: int = 128,
    min_tokens: int = 16,
) -> int:
    """
    Pre-clamp `max_tokens` when we already know `backend_key`'s real context limit.

    Leaves at least `min_tokens` so truly oversized prompts still trigger the
    upstream context_length_exceeded error for client-side history compaction.
    """
    mt = max(1, int(max_tokens))
    limit = get_backend_context_limit(backend_key)
    if not limit or limit <= 0:
        return mt
    est_prompt = estimate_request_tokens(messages, extra)
    if est_prompt + mt <= limit - safety_margin:
        return mt
    available = limit - est_prompt - safety_margin
    if available < min_tokens:
        # Still cap below `limit` if `mt >= limit`, otherwise keep `min_tokens`
        return min(mt, max(min_tokens, limit - safety_margin))
    return min(mt, available)



def _env_bool(name: str, default: bool = False) -> bool:
    raw = os.getenv(name)
    if raw is None:
        return default
    return raw.strip().lower() in ("1", "true", "yes", "on")


def request_has_tools(tools: Any) -> bool:
    return isinstance(tools, list) and len(tools) > 0


def messages_have_tool_protocol(messages: Optional[Sequence[Dict[str, Any]]]) -> bool:
    """True if history already includes tool calls or tool results."""
    for m in messages or []:
        if not isinstance(m, dict):
            continue
        role = m.get("role")
        if role == "tool":
            return True
        if m.get("tool_calls"):
            return True
        if role == "assistant" and m.get("function_call"):
            return True
    return False


def messages_have_rich_content(messages: Optional[Sequence[Dict[str, Any]]]) -> bool:
    """True when any message content is a non-string part list (images, etc.)."""
    for m in messages or []:
        if isinstance(m, dict) and isinstance(m.get("content"), list):
            return True
    return False


def should_preserve_client_transcript(
    tools: Any,
    messages: Optional[Sequence[Dict[str, Any]]] = None,
) -> bool:
    """
    Client owns the transcript: do not inject a system prompt or merge memory.

    Covers tool schemas, in-progress tool loops, and multimodal parts.
    """
    return (
        request_has_tools(tools)
        or messages_have_tool_protocol(messages)
        or messages_have_rich_content(messages)
    )


def should_bypass_memory_merge(
    tools: Any,
    messages: Optional[Sequence[Dict[str, Any]]] = None,
) -> bool:
    """Avoid rewriting client history when a tool or vision turn is active."""
    return should_preserve_client_transcript(tools, messages)


def is_tool_continuation(messages: Optional[Sequence[Dict[str, Any]]]) -> bool:
    """
    True when the client is mid tool-loop and the serving model must not change.

    A fresh user turn (latest message role is user) is not a continuation, even
    if older history contains tool results.
    """
    msgs = [m for m in (messages or []) if isinstance(m, dict)]
    if not msgs:
        return False
    last = msgs[-1]
    role = last.get("role")
    if role == "tool":
        return True
    if role == "assistant" and (last.get("tool_calls") or last.get("function_call")):
        return True
    if role != "user" and messages_have_tool_protocol(msgs):
        return True
    return False


def should_skip_response_cache(
    tools: Any,
    messages: Optional[Sequence[Dict[str, Any]]] = None,
    stream: bool = False,
) -> bool:
    if stream:
        return True
    return should_bypass_memory_merge(tools, messages)


def resolve_max_tokens(
    body: Optional[Dict[str, Any]],
    default: int,
    *,
    cap: Optional[int] = None,
) -> int:
    """
    Honor max_tokens, else max_completion_tokens (newer OpenAI clients).

    `cap` is an exclusive upper bound (typically context_window - reserve).
    """
    data = body or {}
    raw = data.get("max_tokens")
    if raw is None:
        raw = data.get("max_completion_tokens")
    if raw is None:
        value = int(default)
    else:
        value = int(raw)
    if cap is not None:
        value = min(value, int(cap))
    return max(1, value)


def build_passthrough_extra(
    body: Optional[Dict[str, Any]],
    *,
    deny: Optional[Sequence[str]] = None,
) -> Dict[str, Any]:
    """
    Forward client body fields the proxy does not own.

    Includes tools, tool_choice, stream_options, response_format, top_p,
    stop, reasoning fields, and any unknown vendor extensions. Drops fields
    the proxy sets itself so a client cannot override model routing or stream.
    """
    data = body or {}
    blocked = set(_OWNED_BODY_FIELDS)
    if deny:
        blocked.update(deny)
    extra: Dict[str, Any] = {}
    for key, value in data.items():
        if key in blocked or value is None:
            continue
        extra[key] = value
    return extra


def stream_options_want_usage(extra: Optional[Dict[str, Any]]) -> bool:
    opts = (extra or {}).get("stream_options")
    return isinstance(opts, dict) and bool(opts.get("include_usage"))


def stable_session_id(
    *,
    header_id: Optional[str] = None,
    conversation_id: Optional[str] = None,
    messages: Optional[Sequence[Dict[str, Any]]] = None,
    user: Optional[str] = None,
    fallback: str = "default",
) -> str:
    """
    Session key for Switchyard latch state.

    Prefer an explicit conversation id. Agents usually omit `user`, so fall
    back to a hash of the client system prompt (stable across a task) before
    using `user`, which would otherwise collapse every client onto one latch.
    """
    for candidate in (header_id, conversation_id):
        text = (candidate or "").strip()
        if text:
            return text
    for m in messages or []:
        if not isinstance(m, dict) or m.get("role") != "system":
            continue
        content = m.get("content")
        if isinstance(content, list):
            content = json.dumps(content, ensure_ascii=False, sort_keys=True)
        if isinstance(content, str) and content.strip():
            digest = hashlib.sha256(content.encode("utf-8")).hexdigest()[:16]
            return f"sys:{digest}"
    text = (user or "").strip()
    if text:
        return text
    return fallback


def build_tools_extra(
    tools: Any = None,
    tool_choice: Any = None,
    parallel_tool_calls: Any = None,
) -> Dict[str, Any]:
    """Fields to merge into the upstream chat.completions body."""
    extra: Dict[str, Any] = {}
    if request_has_tools(tools):
        extra["tools"] = tools
    if tool_choice is not None:
        extra["tool_choice"] = tool_choice
    if parallel_tool_calls is not None:
        extra["parallel_tool_calls"] = parallel_tool_calls
    return extra


_TOOL_EXTRA_KEYS = frozenset(
    {"tools", "tool_choice", "parallel_tool_calls", "functions", "function_call"}
)


def extra_has_tools(extra: Optional[Dict[str, Any]]) -> bool:
    """True when `extra` carries OpenAI tool/function schemas or choice flags."""
    if not isinstance(extra, dict) or not extra:
        return False
    return any(k in extra and extra[k] is not None for k in _TOOL_EXTRA_KEYS)


def strip_tools_from_extra(extra: Optional[Dict[str, Any]]) -> Optional[Dict[str, Any]]:
    """Return a copy of `extra` without tool/function fields (or None if empty)."""
    if not isinstance(extra, dict) or not extra:
        return None
    cleaned = {k: v for k, v in extra.items() if k not in _TOOL_EXTRA_KEYS}
    return cleaned or None


from .prompt_tools import (  # noqa: E402
    PROMPT_TOOL_HEADER,
    apply_prompt_tool_calls_to_completion,
    build_prompt_tools_instructions,
    coerce_tool_arguments,
    inject_prompt_tools_fallback,
    normalize_tool_specs,
    parse_prompt_tool_calls_from_text,
    resolve_tool_name,
)


def apply_ide_tool_nudge(
    messages: List[Dict[str, Any]],
    tools: Any = None,
    *,
    enabled: Optional[bool] = None,
) -> List[Dict[str, Any]]:
    """
    Prepend a short system nudge when the client advertises tools.

    Controlled by IDE_TOOL_NUDGE (default false). Native IDE agents already
    ship their own system prompt; injecting one changes tool-choice behavior.
    """
    if not request_has_tools(tools):
        return list(messages or [])
    use = _env_bool("IDE_TOOL_NUDGE", False) if enabled is None else bool(enabled)
    if not use:
        return list(messages or [])

    out = list(messages or [])
    # Skip if an equivalent nudge is already present
    for m in out:
        if m.get("role") == "system":
            c = m.get("content") or ""
            if isinstance(c, str) and "IDE coding agent with tools" in c:
                return out

    out.insert(0, {"role": "system", "content": IDE_TOOL_NUDGE_TEXT})
    return out


def extract_tool_calls(result: Dict[str, Any]) -> List[Dict[str, Any]]:
    try:
        msg = result["choices"][0].get("message") or {}
        tcs = msg.get("tool_calls")
        return list(tcs) if isinstance(tcs, list) else []
    except (KeyError, IndexError, TypeError):
        return []


def response_has_tool_calls(result: Optional[Dict[str, Any]]) -> bool:
    return bool(extract_tool_calls(result or {}))


def message_content_for_memory(result: Dict[str, Any]) -> str:
    """Assistant text only; empty when the model issued tool_calls without prose."""
    try:
        msg = result["choices"][0].get("message") or {}
        content = msg.get("content")
        if content:
            return content if isinstance(content, str) else str(content)
    except (KeyError, IndexError, TypeError):
        pass
    return ""


def _error_blob(payload: Any) -> str:
    if payload is None:
        return ""
    if isinstance(payload, str):
        return payload
    try:
        return json.dumps(payload, ensure_ascii=False)
    except (TypeError, ValueError):
        return str(payload)


def is_context_length_error(
    message: str = "",
    payload: Any = None,
    status: Optional[int] = None,
) -> bool:
    """True when an upstream failure is a context / token-limit overflow."""
    blob = " ".join(part for part in (message or "", _error_blob(payload)) if part)
    if not blob:
        return False
    cleaned_blob = _PYDANTIC_INPUT_ECHO_RE.sub("", blob)
    if _CONTEXT_ERROR_RE.search(cleaned_blob):
        return True
    if isinstance(payload, dict):
        err = payload.get("error") if isinstance(payload.get("error"), dict) else payload
        code = str((err or {}).get("code") or "")
        if code in ("context_length_exceeded", "context_length_exceeded_error"):
            return True
    if status == 413 and re.search(r"token|context|length", cleaned_blob, re.IGNORECASE):
        return True
    return False


def parse_upstream_context_overflow(
    message: str = "",
    payload: Any = None,
    exc: Optional[BaseException] = None,
) -> Optional[Tuple[int, Optional[int], Optional[int]]]:
    """
    Extract `(max_context, prompt_tokens, completion_tokens)` from an upstream
    vLLM / SGLang / NIM context-length error response when present.
    """
    parts = [message or "", _error_blob(payload)]
    if exc is not None:
        parts.append(str(exc))
        response = getattr(exc, "response", None)
        if response is not None:
            try:
                parts.append(_error_blob(response.json()))
            except Exception:
                try:
                    parts.append(response.text or "")
                except Exception:
                    pass
    blob = " ".join(p for p in parts if p)
    if not blob:
        return None

    ctx_match = _MAX_CONTEXT_LEN_RE.search(blob)
    if not ctx_match:
        return None
    max_context = int(next(g for g in ctx_match.groups() if g is not None))

    prompt_tokens: Optional[int] = None
    completion_tokens: Optional[int] = None

    both_match = _MSG_AND_COMPLETION_TOKENS_RE.search(blob)
    if both_match:
        groups = [g for g in both_match.groups() if g is not None]
        if len(groups) >= 2:
            prompt_tokens = int(groups[0])
            completion_tokens = int(groups[1])
    if prompt_tokens is None:
        p_match = _PROMPT_TOKENS_ONLY_RE.search(blob)
        if p_match:
            p_str = next((g for g in p_match.groups() if g is not None), None)
            if p_str is not None:
                prompt_tokens = int(p_str)

    return max_context, prompt_tokens, completion_tokens


def clamped_max_tokens_from_upstream_error(
    exc: Optional[BaseException] = None,
    current_max_tokens: Optional[int] = None,
    *,
    message: str = "",
    payload: Any = None,
    messages: Optional[Sequence[Dict[str, Any]]] = None,
    extra: Optional[Dict[str, Any]] = None,
    backend_key: str = "",
    safety_margin: int = 64,
    min_tokens: int = 16,
) -> Optional[int]:
    """
    When an upstream rejects a request solely because `prompt_tokens + max_tokens`
    exceeds the model's `max_context` (even though `prompt_tokens` fits), return
    a clamped `max_tokens` budget so the caller can transparently retry.

    Returns `None` when the prompt itself fills/exceeds `max_context` so the
    error surfaces as `context_length_exceeded` for IDE conversation compaction.
    """
    parsed = parse_upstream_context_overflow(message=message, payload=payload, exc=exc)
    if parsed is None:
        return None
    max_context, prompt_tokens, completion_tokens = parsed
    if max_context <= 0:
        return None

    if backend_key:
        record_backend_context_limit(backend_key, max_context)

    effective_current = (
        int(current_max_tokens)
        if current_max_tokens is not None
        else completion_tokens
    )

    if prompt_tokens is None and (messages or extra):
        prompt_tokens = estimate_request_tokens(messages, extra)

    if prompt_tokens is None:
        if effective_current is not None and effective_current >= max_context:
            fallback = max(min_tokens, max_context // 2)
            return fallback if fallback < effective_current else None
        return None

    remaining = max_context - prompt_tokens
    if remaining < min_tokens:
        # Prompt alone leaves no room for a completion; cannot fix by clamping max_tokens.
        return None

    budget = remaining - safety_margin
    if budget < min_tokens:
        budget = max(1, remaining - 8)

    if effective_current is not None and budget >= effective_current:
        return None
    return int(budget)



def is_tool_unsupported_error(
    message: str = "",
    payload: Any = None,
    exc: Optional[BaseException] = None,
) -> bool:
    """True when upstream rejects a request because tool calling is disabled/unsupported."""
    parts = [message or "", _error_blob(payload)]
    if exc is not None:
        parts.append(str(exc))
        response = getattr(exc, "response", None)
        if response is not None:
            try:
                parts.append(_error_blob(response.json()))
            except Exception:
                try:
                    parts.append(response.text or "")
                except Exception:
                    pass
    blob = " ".join(p for p in parts if p)
    if not blob:
        return False
    return bool(_TOOL_UNSUPPORTED_RE.search(blob))


def openai_error_from_upstream(
    exc: BaseException,
    *,
    fallback_code: str = "upstream_error",
) -> Tuple[Dict[str, Any], int]:
    """
    Map an upstream chat failure to an OpenAI-style error body and HTTP status.

    Context overflows become `context_length_exceeded` / 400 so IDE clients
    can compact history. Other failures keep the upstream status when known.
    """
    status: Optional[int] = None
    payload: Any = None
    message = str(exc)
    response = getattr(exc, "response", None)
    if response is not None:
        try:
            status = int(response.status_code)
        except (TypeError, ValueError):
            status = None
        try:
            payload = response.json()
        except Exception:
            try:
                message = response.text or message
            except Exception:
                pass
        if isinstance(payload, dict):
            err = payload.get("error")
            if isinstance(err, dict) and err.get("message"):
                message = str(err.get("message"))
            elif payload.get("message"):
                message = str(payload.get("message"))

    if is_context_length_error(message, payload, status):
        return (
            {
                "error": {
                    "message": message or "This model's maximum context length was exceeded.",
                    "type": "invalid_request_error",
                    "code": "context_length_exceeded",
                }
            },
            400,
        )

    if is_tool_unsupported_error(message, payload, exc):
        hint = (
            " (Hint: NVIDIA's catalog NIM image for this model disables tool calling. "
            "Self-host with Model-Free NIM — nvcr.io/nim/nvidia/sglang-model-free-nim:latest "
            "with NIM_MODEL_PATH=hf://Qwen/Qwen2.5-Coder-32B-Instruct, "
            "NIM_SERVED_MODEL_NAME=qwen/qwen2.5-coder-32b-instruct, and "
            'NIM_PASSTHROUGH_ARGS="--tool-call-parser qwen25" — and stop any old catalog container.)'
        )
        if "Model-Free NIM" not in (message or ""):
            message = (message or "Tool use is not enabled on the upstream backend.") + hint

    http_status = status if status and 400 <= status < 600 else 500
    err_type = "invalid_request_error" if http_status < 500 else "server_error"
    code = fallback_code
    if isinstance(payload, dict):
        err = payload.get("error")
        if isinstance(err, dict):
            err_type = str(err.get("type") or err_type)
            code = str(err.get("code") or code)
    return (
        {
            "error": {
                "message": message or "Upstream chat completion failed.",
                "type": err_type,
                "code": code,
            }
        },
        http_status,
    )


# Model id fragments known to support OpenAI-style tool calling well on
# NIM / vLLM (function-calling tuned instruct models).
TOOL_CAPABLE_HINTS = (
    "qwen3",
    "qwen2.5-coder",
    "qwen2.5-72b",
    "qwen2.5-32b",
    "qwen2.5-14b",
    "qwen2.5-7b",
    "llama-3.3",
    "llama-3.1-70b",
    "llama-3.1-405b",
    "mistral-large",
    "mixtral-8x22b",
    "deepseek-v3",
    "deepseek-r1",
    "deepseek-coder",
    "kimi-k2",
    "kimi-k3",
    "gpt-oss",
    "devstral",
    "codestral",
    "firefunction",
    "nemotron-4-340b",
    "command-r",
)

REASONING_HINTS = (
    "deepseek-r1",
    "qwen3",
    "qwq",
    "reasoning",
    "think",
    "kimi-k2",
    "kimi-k3",
    "gpt-oss",
)


def looks_tool_capable(model_id: str) -> bool:
    """Heuristic: does this model id look like a function-calling tuned model?"""
    mid = (model_id or "").lower()
    if not mid:
        return False
    return any(h in mid for h in TOOL_CAPABLE_HINTS)


def looks_reasoning_capable(model_id: str) -> bool:
    mid = (model_id or "").lower()
    if not mid:
        return False
    return any(h in mid for h in REASONING_HINTS)


def model_capabilities(
    model_id: str,
    *,
    tools: Optional[bool] = None,
    reasoning: Optional[bool] = None,
    route: bool = False,
) -> Dict[str, bool]:
    """Non-standard capability flags clients already tolerate on /v1/models."""
    return {
        "tools": True if route else (looks_tool_capable(model_id) if tools is None else bool(tools)),
        "reasoning": looks_reasoning_capable(model_id) if reasoning is None else bool(reasoning),
    }


def annotate_model_entry(entry: Dict[str, Any], *, route: bool = False) -> Dict[str, Any]:
    """Add capabilities (and context_window if missing) onto a /v1/models item."""
    model_id = str(entry.get("id") or "")
    is_route = route or entry.get("root") == "switchyard-route" or bool(entry.get("strategy"))
    caps = model_capabilities(model_id, route=is_route)
    existing = entry.get("capabilities")
    if isinstance(existing, dict):
        caps = {**caps, **{k: bool(v) for k, v in existing.items()}}
    entry["capabilities"] = caps
    if "context_window" not in entry and entry.get("effective_context_window"):
        entry["context_window"] = entry["effective_context_window"]
    return entry


def warn_if_not_tool_capable(model_id: str, *, app_name: str = "ide") -> None:
    if looks_tool_capable(model_id):
        return
    print(
        f"[ide-tools] WARNING: model '{model_id}' is not in the known tool-capable "
        f"list for {app_name}. IDE agents (Cline/Cursor) may ignore tool schemas and "
        f"ask the user to paste code instead. Consider a function-calling tuned model "
        f"(e.g. qwen2.5-coder / qwen3 / llama-3.3 / kimi / deepseek)."
    )
