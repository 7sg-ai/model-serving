"""
OpenAI-compatible SSE (Server-Sent Events) streaming helpers.

Cline and most IDE clients send chat.completions with stream=true and expect
text/event-stream bodies. Proxies must not call response.json() on SSE.

Tool calling: upstream may emit delta.tool_calls; SSE bytes are proxied
unchanged. Synthesized SSE from full completions includes tool_calls.
"""
from __future__ import annotations

import json
import logging
import time
from typing import Any, Callable, Dict, Iterator, List, Optional

import requests

from .openai_chat import normalize_chat_url

logger = logging.getLogger(__name__)

SSE_HEADERS = {
    "Cache-Control": "no-cache",
    "X-Accel-Buffering": "no",
}


def extract_stream_delta_text(payload: Dict[str, Any]) -> str:
    """Pull assistant text delta from one OpenAI chat.completion.chunk object."""
    try:
        choice0 = payload["choices"][0]
        delta = choice0.get("delta") or {}
        content = delta.get("content")
        if content:
            return content if isinstance(content, str) else str(content)
        message = choice0.get("message") or {}
        content = message.get("content")
        if content:
            return content if isinstance(content, str) else str(content)
        text = choice0.get("text")
        if text:
            return text if isinstance(text, str) else str(text)
    except (KeyError, IndexError, TypeError):
        pass
    return ""


def parse_sse_data_line(line: str) -> Optional[Dict[str, Any]]:
    """Parse one SSE line. Returns dict payload, None for [DONE]/empty/non-data."""
    line = (line or "").strip()
    if not line or line.startswith(":"):
        return None
    if not line.startswith("data:"):
        return None
    data = line[5:].strip()
    if not data or data == "[DONE]":
        return None
    try:
        obj = json.loads(data)
    except json.JSONDecodeError:
        return None
    return obj if isinstance(obj, dict) else None


def post_chat_stream(
    url: str,
    messages: List[Dict[str, Any]],
    *,
    model: str,
    temperature: float = 0.7,
    max_tokens: int = 1024,
    api_key: str = "",
    timeout: float = 300.0,
    extra: Optional[Dict[str, Any]] = None,
    session: Optional[requests.Session] = None,
    headers: Optional[Dict[str, str]] = None,
    allow_prompt_tool_fallback: bool = True,
) -> requests.Response:
    """
    POST chat/completions with stream=true. Returns an open streaming Response.
    Caller must close the response (generators below do this).
    """
    endpoint = normalize_chat_url(url)
    if not endpoint:
        raise ValueError("post_chat_stream: empty url")

    from .openai_tools import (
        clamp_max_tokens_for_backend,
        clamped_max_tokens_from_upstream_error,
        extra_has_tools,
        inject_prompt_tools_fallback,
        is_backend_tool_unsupported,
        is_tool_unsupported_error,
        record_backend_tool_unsupported,
    )

    original_tools = (extra or {}).get("tools") if isinstance(extra, dict) else None
    send_messages = messages
    send_extra = extra
    if (
        allow_prompt_tool_fallback
        and extra_has_tools(extra)
        and is_backend_tool_unsupported(endpoint)
    ):
        send_messages, send_extra = inject_prompt_tools_fallback(messages, extra)

    effective_mt = clamp_max_tokens_for_backend(
        endpoint, max_tokens, send_messages, send_extra
    )

    def _build_stream_payload(
        msgs: List[Dict[str, Any]],
        ext: Optional[Dict[str, Any]],
        mt_val: int,
    ) -> Dict[str, Any]:
        body: Dict[str, Any] = {
            "model": model,
            "messages": msgs,
            "temperature": temperature,
            "max_tokens": mt_val,
            "stream": True,
        }
        if ext:
            body.update(ext)
            body["max_tokens"] = mt_val
            body["stream"] = True
        return body

    payload = _build_stream_payload(send_messages, send_extra, effective_mt)

    hdrs = {"Content-Type": "application/json", "Accept": "text/event-stream"}
    if headers:
        hdrs.update(headers)
    key = (api_key or "").strip()
    if key and "Authorization" not in hdrs:
        hdrs["Authorization"] = f"Bearer {key}"

    http = session or requests
    connect_t = min(30.0, float(timeout) if timeout else 30.0)
    read_t = float(timeout) if timeout else 300.0

    def _tag_tools(r: requests.Response) -> requests.Response:
        if isinstance(original_tools, list) and original_tools:
            try:
                r._prompt_tools_schema = original_tools  # type: ignore[attr-defined]
            except Exception:
                pass
        return r

    resp = http.post(
        endpoint,
        json=payload,
        headers=hdrs,
        timeout=(connect_t, read_t),
        stream=True,
    )
    try:
        resp.raise_for_status()
    except Exception as exc:
        if (
            allow_prompt_tool_fallback
            and is_tool_unsupported_error(exc=exc)
            and extra_has_tools(send_extra)
        ):
            try:
                resp.close()
            except Exception:
                pass
            record_backend_tool_unsupported(endpoint)
            send_messages, send_extra = inject_prompt_tools_fallback(messages, extra)
            effective_mt = clamp_max_tokens_for_backend(
                endpoint, max_tokens, send_messages, send_extra
            )
            payload = _build_stream_payload(send_messages, send_extra, effective_mt)
            resp = http.post(
                endpoint,
                json=payload,
                headers=hdrs,
                timeout=(connect_t, read_t),
                stream=True,
            )
            try:
                resp.raise_for_status()
                return _tag_tools(resp)
            except Exception as fallback_exc:
                exc = fallback_exc

        retry_mt = clamped_max_tokens_from_upstream_error(
            exc,
            effective_mt,
            messages=send_messages,
            extra=send_extra,
            backend_key=endpoint,
        )
        if retry_mt is not None and retry_mt < effective_mt:
            try:
                resp.close()
            except Exception:
                pass
            logger.warning(
                "Streaming upstream %s rejected max_tokens=%s due to context limit; retrying with max_tokens=%s",
                endpoint,
                effective_mt,
                retry_mt,
            )
            payload["max_tokens"] = retry_mt
            resp = http.post(
                endpoint,
                json=payload,
                headers=hdrs,
                timeout=(connect_t, read_t),
                stream=True,
            )
            resp.raise_for_status()
            return _tag_tools(resp)
        try:
            resp.close()
        except Exception:
            pass
        raise
    return _tag_tools(resp)


def _line_may_start_tool_call(line: str, spec_names: List[str]) -> bool:
    """True when `line` could be the start of a prompt-based tool call."""
    s = (line or "").strip()
    if not s:
        return False
    low = s.lower()
    if (
        "<function_call" in low
        or "<tool_call" in low
        or "<function=" in low
        or "tool_calls:" in low
        or low.startswith("```")
        or (s.startswith("{") and ('"name"' in s or len(s) < 16))
    ):
        return True
    cleaned = low.strip("*# \t")
    for name in spec_names:
        if cleaned.startswith(f"{name}:"):
            return True
    return False


def _sse_chunk_bytes(
    *,
    resp_id: str,
    created: int,
    model: str,
    delta: Dict[str, Any],
    finish_reason: Optional[str] = None,
    usage: Optional[Dict[str, Any]] = None,
) -> bytes:
    chunk: Dict[str, Any] = {
        "id": resp_id,
        "object": "chat.completion.chunk",
        "created": created,
        "model": model,
        "choices": [
            {
                "index": 0,
                "delta": delta,
                "finish_reason": finish_reason,
            }
        ],
    }
    if isinstance(usage, dict):
        chunk["usage"] = usage
    return f"data: {json.dumps(chunk, ensure_ascii=False)}\n\n".encode("utf-8")


def iter_upstream_sse(
    upstream: requests.Response,
    *,
    on_delta: Optional[Callable[[str], None]] = None,
    ensure_done: bool = True,
) -> Iterator[bytes]:
    """Yield SSE bytes from upstream; optionally collect content deltas and parse prompt tool calls."""
    tools_schema = getattr(upstream, "_prompt_tools_schema", None)
    if tools_schema:
        yield from _iter_upstream_sse_with_tools(
            upstream,
            tools_schema=tools_schema,
            on_delta=on_delta,
            ensure_done=ensure_done,
        )
        return

    assistant_parts: List[str] = []
    line_carry = ""
    try:
        for raw in upstream.iter_content(chunk_size=1024):
            if not raw:
                continue
            try:
                text = raw.decode("utf-8", errors="ignore")
            except Exception:
                text = ""
            if text:
                combined = line_carry + text
                lines = combined.splitlines(keepends=True)
                if lines and not lines[-1].endswith(("\n", "\r")):
                    line_carry = lines.pop()
                else:
                    line_carry = ""
                for line in lines:
                    payload = parse_sse_data_line(line.rstrip("\r\n"))
                    if payload is None:
                        continue
                    delta = extract_stream_delta_text(payload)
                    if delta:
                        assistant_parts.append(delta)
                        if on_delta:
                            try:
                                on_delta(delta)
                            except Exception:
                                logger.debug("on_delta failed", exc_info=True)
            yield raw

        if line_carry:
            payload = parse_sse_data_line(line_carry)
            if payload is not None:
                delta = extract_stream_delta_text(payload)
                if delta:
                    assistant_parts.append(delta)
                    if on_delta:
                        try:
                            on_delta(delta)
                        except Exception:
                            pass

        if ensure_done:
            yield b"data: [DONE]\n\n"
    finally:
        try:
            upstream.close()
        except Exception:
            pass
        try:
            upstream._collected_assistant_text = "".join(assistant_parts)  # type: ignore[attr-defined]
        except Exception:
            pass


def _iter_upstream_sse_with_tools(
    upstream: requests.Response,
    *,
    tools_schema: Any,
    on_delta: Optional[Callable[[str], None]] = None,
    ensure_done: bool = True,
) -> Iterator[bytes]:
    """Stream SSE while converting prompt-based tool calls in delta.content to delta.tool_calls."""
    from .prompt_tools import normalize_tool_specs, parse_prompt_tool_calls_from_text

    spec_names = [n.lower() for n in normalize_tool_specs(tools_schema)]
    assistant_parts: List[str] = []
    line_carry = ""
    content_buf = ""
    holding_for_tool = False
    native_tool_calls_seen = False
    role_emitted = False
    resp_id = f"chatcmpl-{int(time.time())}"
    created = int(time.time())
    model_out = "unknown"
    finish_reason: Optional[str] = None
    last_usage: Optional[Dict[str, Any]] = None

    def _emit_text_piece(piece: str) -> Iterator[bytes]:
        nonlocal role_emitted
        if not piece:
            return
        if not role_emitted:
            role_emitted = True
            yield _sse_chunk_bytes(
                resp_id=resp_id, created=created, model=model_out, delta={"role": "assistant"}
            )
        assistant_parts.append(piece)
        if on_delta:
            try:
                on_delta(piece)
            except Exception:
                logger.debug("on_delta failed", exc_info=True)
        yield _sse_chunk_bytes(
            resp_id=resp_id, created=created, model=model_out, delta={"content": piece}
        )

    def _process_payload(payload: Dict[str, Any], raw_line: str) -> Iterator[bytes]:
        nonlocal resp_id, created, model_out, finish_reason, last_usage
        nonlocal content_buf, holding_for_tool, native_tool_calls_seen, role_emitted

        if payload.get("id"):
            resp_id = str(payload["id"])
        if payload.get("created"):
            try:
                created = int(payload["created"])
            except (TypeError, ValueError):
                pass
        if payload.get("model"):
            model_out = str(payload["model"])
        if isinstance(payload.get("usage"), dict):
            last_usage = payload["usage"]

        choices = payload.get("choices")
        if not isinstance(choices, list) or not choices:
            if native_tool_calls_seen:
                yield (raw_line.rstrip("\r\n") + "\n\n").encode("utf-8")
            return

        choice0 = choices[0] if isinstance(choices[0], dict) else {}
        if choice0.get("finish_reason"):
            finish_reason = str(choice0["finish_reason"])
        delta = choice0.get("delta") if isinstance(choice0.get("delta"), dict) else {}

        if delta.get("tool_calls"):
            if not native_tool_calls_seen:
                native_tool_calls_seen = True
                if content_buf:
                    yield from _emit_text_piece(content_buf)
                    content_buf = ""
            yield (raw_line.rstrip("\r\n") + "\n\n").encode("utf-8")
            return

        if native_tool_calls_seen:
            text_piece = extract_stream_delta_text(payload)
            if text_piece:
                assistant_parts.append(text_piece)
                if on_delta:
                    try:
                        on_delta(text_piece)
                    except Exception:
                        pass
            yield (raw_line.rstrip("\r\n") + "\n\n").encode("utf-8")
            return

        if delta.get("role") and not role_emitted:
            role_emitted = True
            yield _sse_chunk_bytes(
                resp_id=resp_id, created=created, model=model_out, delta={"role": str(delta["role"])}
            )

        if delta.get("reasoning_content"):
            yield _sse_chunk_bytes(
                resp_id=resp_id,
                created=created,
                model=model_out,
                delta={"reasoning_content": str(delta["reasoning_content"])},
            )

        text_piece = extract_stream_delta_text(payload)
        if not text_piece:
            return

        content_buf += text_piece
        while not holding_for_tool and "\n" in content_buf:
            first_line, rest = content_buf.split("\n", 1)
            if _line_may_start_tool_call(first_line, spec_names):
                holding_for_tool = True
                break
            yield from _emit_text_piece(first_line + "\n")
            content_buf = rest

        if not holding_for_tool and _line_may_start_tool_call(content_buf, spec_names):
            holding_for_tool = True

    try:
        for raw in upstream.iter_content(chunk_size=1024):
            if not raw:
                continue
            try:
                text = raw.decode("utf-8", errors="ignore")
            except Exception:
                text = ""
            if not text:
                continue
            combined = line_carry + text
            lines = combined.splitlines(keepends=True)
            if lines and not lines[-1].endswith(("\n", "\r")):
                line_carry = lines.pop()
            else:
                line_carry = ""
            for line in lines:
                stripped = line.rstrip("\r\n")
                payload = parse_sse_data_line(stripped)
                if payload is not None:
                    yield from _process_payload(payload, stripped)

        if line_carry:
            stripped = line_carry.rstrip("\r\n")
            payload = parse_sse_data_line(stripped)
            if payload is not None:
                yield from _process_payload(payload, stripped)

        if not native_tool_calls_seen:
            cleaned_tail, parsed_tools = parse_prompt_tool_calls_from_text(
                content_buf, tools=tools_schema
            )
            if parsed_tools:
                if cleaned_tail:
                    yield from _emit_text_piece(cleaned_tail)
                if not role_emitted:
                    role_emitted = True
                    yield _sse_chunk_bytes(
                        resp_id=resp_id,
                        created=created,
                        model=model_out,
                        delta={"role": "assistant"},
                    )
                for i, tc in enumerate(parsed_tools):
                    fn = tc.get("function") or {}
                    delta_tc = {
                        "index": i,
                        "id": tc.get("id") or f"call_{i}",
                        "type": "function",
                        "function": {
                            "name": fn.get("name") or "",
                            "arguments": fn.get("arguments") or "{}",
                        },
                    }
                    yield _sse_chunk_bytes(
                        resp_id=resp_id,
                        created=created,
                        model=model_out,
                        delta={"tool_calls": [delta_tc]},
                    )
                yield _sse_chunk_bytes(
                    resp_id=resp_id,
                    created=created,
                    model=model_out,
                    delta={},
                    finish_reason="tool_calls",
                    usage=last_usage,
                )
            else:
                if content_buf:
                    yield from _emit_text_piece(content_buf)
                yield _sse_chunk_bytes(
                    resp_id=resp_id,
                    created=created,
                    model=model_out,
                    delta={},
                    finish_reason=finish_reason or "stop",
                    usage=last_usage,
                )

        if ensure_done:
            yield b"data: [DONE]\n\n"
    finally:
        try:
            upstream.close()
        except Exception:
            pass
        try:
            upstream._collected_assistant_text = "".join(assistant_parts)  # type: ignore[attr-defined]
        except Exception:
            pass




def flask_sse_from_upstream(
    upstream: requests.Response,
    *,
    on_complete: Optional[Callable[[str], None]] = None,
    status: int = 200,
):
    """Flask Response that proxies upstream OpenAI SSE.

    Stops reading (and closes the upstream request, so the model server aborts
    generation) as soon as the client disconnects.
    """
    from flask import Response, has_request_context, request

    collected: List[str] = []
    client_gone = (
        request.environ.get("waitress.client_disconnected") if has_request_context() else None
    )

    def _on_delta(delta: str) -> None:
        collected.append(delta)

    def generate() -> Iterator[bytes]:
        chunks = iter_upstream_sse(upstream, on_delta=_on_delta, ensure_done=True)
        finished = False
        try:
            for chunk in chunks:
                if client_gone is not None and client_gone():
                    logger.info("client disconnected; closing upstream stream")
                    break
                yield chunk
            else:
                finished = True
        finally:
            chunks.close()
            try:
                upstream.close()
            except Exception:
                pass
            if on_complete and finished:
                try:
                    on_complete("".join(collected))
                except Exception:
                    logger.debug("on_complete failed", exc_info=True)

    return Response(
        generate(),
        status=status,
        mimetype="text/event-stream",
        headers=dict(SSE_HEADERS),
    )


def tag_anthropic_upstream(response, upstream: requests.Response):
    """Mark a proxied OpenAI SSE response so the Messages adapter can translate it."""
    try:
        response._anthropic_upstream = upstream
    except Exception:
        pass
    return response



def completion_to_sse_chunks(
    result: Dict[str, Any],
    *,
    model: Optional[str] = None,
    chunk_chars: int = 48,
    tools: Any = None,
) -> Iterator[str]:
    """Convert a non-stream chat.completion JSON body into SSE chunk lines.

    Emits delta.tool_calls when the completion message includes tool_calls so
    IDE clients can run tools even on the synthesize-SSE path.
    """
    from .prompt_tools import apply_prompt_tool_calls_to_completion

    result = apply_prompt_tool_calls_to_completion(result, tools=tools)
    created = int(result.get("created") or time.time())
    resp_id = result.get("id") or f"chatcmpl-{created}"
    model_out = model or result.get("model") or "unknown"
    text = ""
    finish_reason = "stop"
    tool_calls: List[Dict[str, Any]] = []
    reasoning_content: Optional[str] = None
    try:
        choice0 = result["choices"][0]
        finish_reason = choice0.get("finish_reason") or "stop"
        msg = choice0.get("message") or {}
        text = msg.get("content") or choice0.get("text") or ""
        reasoning = msg.get("reasoning_content")
        if isinstance(reasoning, str) and reasoning:
            reasoning_content = reasoning
        tcs = msg.get("tool_calls")
        if isinstance(tcs, list):
            tool_calls = tcs
            if finish_reason in (None, "", "stop"):
                finish_reason = "tool_calls"
    except (KeyError, IndexError, TypeError):
        text = ""

    role_chunk = {
        "id": resp_id,
        "object": "chat.completion.chunk",
        "created": created,
        "model": model_out,
        "choices": [{"index": 0, "delta": {"role": "assistant"}, "finish_reason": None}],
    }
    yield f"data: {json.dumps(role_chunk, ensure_ascii=False)}\n\n"

    if reasoning_content:
        chunk = {
            "id": resp_id,
            "object": "chat.completion.chunk",
            "created": created,
            "model": model_out,
            "choices": [
                {
                    "index": 0,
                    "delta": {"reasoning_content": reasoning_content},
                    "finish_reason": None,
                }
            ],
        }
        yield f"data: {json.dumps(chunk, ensure_ascii=False)}\n\n"

    if not isinstance(text, str):
        text = str(text or "")

    # Prefer content first, then tool_calls (OpenAI-compatible)
    if text and not tool_calls:
        step = max(1, int(chunk_chars))
        for i in range(0, len(text), step):
            piece = text[i : i + step]
            chunk = {
                "id": resp_id,
                "object": "chat.completion.chunk",
                "created": created,
                "model": model_out,
                "choices": [
                    {"index": 0, "delta": {"content": piece}, "finish_reason": None}
                ],
            }
            yield f"data: {json.dumps(chunk, ensure_ascii=False)}\n\n"
    elif text and tool_calls:
        step = max(1, int(chunk_chars))
        for i in range(0, len(text), step):
            piece = text[i : i + step]
            chunk = {
                "id": resp_id,
                "object": "chat.completion.chunk",
                "created": created,
                "model": model_out,
                "choices": [
                    {"index": 0, "delta": {"content": piece}, "finish_reason": None}
                ],
            }
            yield f"data: {json.dumps(chunk, ensure_ascii=False)}\n\n"

    for i, tc in enumerate(tool_calls):
        if not isinstance(tc, dict):
            continue
        fn = tc.get("function") or {}
        delta_tc = {
            "index": int(tc.get("index", i)),
            "id": tc.get("id") or f"call_{i}",
            "type": tc.get("type") or "function",
            "function": {
                "name": fn.get("name") or "",
                "arguments": fn.get("arguments") or "",
            },
        }
        chunk = {
            "id": resp_id,
            "object": "chat.completion.chunk",
            "created": created,
            "model": model_out,
            "choices": [
                {
                    "index": 0,
                    "delta": {"tool_calls": [delta_tc]},
                    "finish_reason": None,
                }
            ],
        }
        yield f"data: {json.dumps(chunk, ensure_ascii=False)}\n\n"

    end_chunk: Dict[str, Any] = {
        "id": resp_id,
        "object": "chat.completion.chunk",
        "created": created,
        "model": model_out,
        "choices": [{"index": 0, "delta": {}, "finish_reason": finish_reason}],
    }
    if isinstance(result.get("usage"), dict):
        # Always attach usage on the terminal chunk. Clients that asked for
        # stream_options.include_usage expect it; others ignore the field.
        end_chunk["usage"] = result["usage"]
    yield f"data: {json.dumps(end_chunk, ensure_ascii=False)}\n\n"
    yield "data: [DONE]\n\n"


def flask_sse_from_completion(
    result: Dict[str, Any],
    *,
    model: Optional[str] = None,
    on_complete: Optional[Callable[[str], None]] = None,
    chunk_chars: int = 48,
):
    """Flask SSE response synthesized from a full chat.completion dict."""
    from flask import Response

    text = ""
    try:
        text = (result.get("choices") or [{}])[0].get("message", {}).get("content") or ""
    except Exception:
        text = ""

    def generate() -> Iterator[str]:
        try:
            for line in completion_to_sse_chunks(
                result, model=model, chunk_chars=chunk_chars
            ):
                yield line
        finally:
            if on_complete:
                try:
                    on_complete(text if isinstance(text, str) else str(text))
                except Exception:
                    logger.debug("on_complete failed", exc_info=True)

    return Response(
        generate(),
        status=200,
        mimetype="text/event-stream",
        headers=dict(SSE_HEADERS),
    )


def tag_anthropic_completion(response, result: Dict[str, Any]):
    """Attach the source completion so Anthropic SSE can be synthesized from it."""
    try:
        response._anthropic_completion = result
    except Exception:
        pass
    return response

