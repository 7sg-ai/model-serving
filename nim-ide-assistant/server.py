"""
NIM Model IDE Coding Assistant - OpenAI Compatible API Server
Can be connected to Cline or Cursor for coding assistance

Tuned for complicated coding workloads:
  - 1M context window
  - High max-token responses for multi-file generation
  - Response caching + conversation memory for faster follow-ups
  - NeMo Switchyard multi-model selection + escalation router
"""
from flask import Flask, request, jsonify
from flask_cors import CORS
import requests
import os
import sys
import copy
from datetime import datetime

# Add parent directory to path for shared modules
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from shared.auth import AuthManager, register_ide_ui_routes
from shared.database import ChatHistory
from shared.cache import ResponseCache, ConversationMemory
from shared.backends import (
    annotate_model_entry,
    apply_ide_tool_nudge,
    apply_prompt_tool_calls_to_completion,
    build_passthrough_extra,
    clamp_max_tokens_for_backend,
    clamped_max_tokens_from_upstream_error,
    extra_has_tools,
    inject_prompt_tools_fallback,
    is_backend_tool_unsupported,
    is_tool_unsupported_error,
    openai_error_from_upstream,
    record_backend_tool_unsupported,
    strip_tools_from_extra,
    warn_if_not_tool_capable,
    flask_sse_from_completion,
    flask_sse_from_upstream,
    message_content_for_memory,
    post_chat_stream,
    resolve_max_tokens,
    should_bypass_memory_merge,
    should_preserve_client_transcript,
    should_skip_response_cache,
    stable_session_id,
    tag_anthropic_completion,
    tag_anthropic_upstream,
)
from shared.backends.anthropic_flask import (
    anthropic_api_key,
    count_tokens_response,
    messages_response,
)
from shared.multinode import (
    BackendPool,
    ClusterInfo,
    apply_flask_multinode,
    get_multinode_config,
    run_flask_app,
)
from shared.deploy import ensure_models_runtime
from shared.deploy.app_engine import resolve_app_engine
from shared.switchyard import (
    get_switchyard_config,
    get_switchyard_router,
    write_routes_toml,
)


app = Flask(__name__)
CORS(app, supports_credentials=True)

# Multi-node / cluster configuration
MN_CFG = get_multinode_config(default_port=8080, app_name="nim-ide-assistant")
apply_flask_multinode(app, MN_CFG)
CLUSTER = ClusterInfo(MN_CFG, app_name="nim-ide-assistant")

# Configuration
NIM_API_URL = os.getenv("NIM_API_URL", "http://localhost:8000/v1/chat/completions")
MODEL_NAME = os.getenv("NIM_MODEL_NAME", "").strip()
API_KEY = os.getenv("API_KEY", "")
# Multi-model deploy happens after Switchyard config is loaded (see below).


# Model Parameters — defaults tuned for complicated coding use cases
# CONTEXT_WINDOW: total prompt budget the assistant will retain/trim to (1M)
# MAX_TOKENS: per-response generation limit (long multi-file code answers)
DEFAULT_MAX_TOKENS = int(os.getenv("MAX_TOKENS", "8192"))
DEFAULT_TEMPERATURE = float(os.getenv("TEMPERATURE", "0.3"))
CONTEXT_WINDOW = int(os.getenv("CONTEXT_WINDOW", "1048576"))

# Cache / memory configuration
CACHE_ENABLED = os.getenv("CACHE_ENABLED", "true").lower() in ("1", "true", "yes")
CACHE_MAX_SIZE = int(os.getenv("CACHE_MAX_SIZE", "256"))
CACHE_TTL_SECONDS = int(os.getenv("CACHE_TTL_SECONDS", "3600"))
MEMORY_MAX_CONVERSATIONS = int(os.getenv("MEMORY_MAX_CONVERSATIONS", "128"))
REQUEST_TIMEOUT = int(os.getenv("REQUEST_TIMEOUT", "300"))

CODING_SYSTEM_PROMPT = (
    "You are an expert coding assistant optimized for complex, multi-file software "
    "engineering tasks. Provide clear, correct, production-quality code. Prefer "
    "complete solutions with necessary imports, error handling, and brief explanations. "
    "When editing existing code, preserve style and only change what is required."
)

# Initialize managers
auth_manager = AuthManager()
chat_history = ChatHistory()
response_cache = ResponseCache(
    max_size=CACHE_MAX_SIZE,
    ttl_seconds=CACHE_TTL_SECONDS,
    enabled=CACHE_ENABLED,
)
conversation_memory = ConversationMemory(
    context_window=CONTEXT_WINDOW,
    max_conversations=MEMORY_MAX_CONVERSATIONS,
)

# --- NeMo Switchyard (multi-model + escalation) ---
SY_CFG = get_switchyard_config(
    default_model_id=MODEL_NAME,
    default_backend_url=NIM_API_URL,
    owned_by="nim-switchyard",
    reload=True,
)
_default_spec = SY_CFG.default_model()
if not MODEL_NAME and _default_spec is not None:
    MODEL_NAME = _default_spec.id
if not MODEL_NAME and not SY_CFG.external_url:
    raise RuntimeError(
        "No model configured for nim-ide-assistant: set SWITCHYARD_CONFIG or NIM_MODEL_NAME."
    )
warn_if_not_tool_capable(MODEL_NAME, app_name="nim-ide-assistant")
# Deploy every Switchyard tier (and default model) in parallel when needed.
_deploy_specs = list(SY_CFG.models) if SY_CFG.models else []
if not _deploy_specs:
    from shared.switchyard.config import DeploymentParams, ModelSpec

    _dep = DeploymentParams()
    if MN_CFG.backend_urls:
        _dep.backend_urls = list(MN_CFG.backend_urls)
    elif NIM_API_URL:
        _dep.backend_urls = [NIM_API_URL]
    _deploy_specs = [
        ModelSpec(name="default", id=MODEL_NAME, role="weak", deployment=_dep)
    ]
_HANDLES = ensure_models_runtime(
    resolve_app_engine("nim"),
    _deploy_specs,
    app_name="nim-ide-assistant",
    default_backend_urls=MN_CFG.backend_urls or ([NIM_API_URL] if NIM_API_URL else []),
)
# Sync primary pool from deployed URLs
_all_urls = []
for _h in _HANDLES:
    _all_urls.extend(_h.urls or [])
if not _all_urls:
    for _m in _deploy_specs:
        _all_urls.extend(list(_m.deployment.backend_urls or []))
if _all_urls:
    # dedupe preserve order
    _seen = set()
    _uniq = []
    for u in _all_urls:
        if u not in _seen:
            _seen.add(u)
            _uniq.append(u)
    NIM_API_URL = _uniq[0]
    CLUSTER.backend_pool = BackendPool(_uniq, strategy=MN_CFG.backend_strategy)
    MN_CFG.backend_urls = list(CLUSTER.backend_pool.urls)
# Keep SY_CFG models in sync with deploy-filled URLs
if SY_CFG.models:
    SY_CFG.models = list(_deploy_specs)
print(
    f"Model runtime: engine={resolve_app_engine('nim')} stacks={len(_HANDLES)} "
    f"models={[getattr(m, 'id', m) for m in _deploy_specs]} "
    f"backends={CLUSTER.backend_pool.all()}"
)
SY_ROUTER = get_switchyard_router(
    SY_CFG,
    fallback_backend=lambda: CLUSTER.next_backend() or NIM_API_URL,
    fallback_model_id=MODEL_NAME,
    reload=True,
)
if SY_CFG.enabled and SY_CFG.routes_toml_path:
    try:
        path = write_routes_toml(SY_CFG, SY_CFG.routes_toml_path)
        print(f"Switchyard routes.toml written: {path}")
    except Exception as exc:
        print(f"Switchyard routes.toml export failed: {exc}")


def verify_api_key(req):
    """Verify API key from Authorization: Bearer or Anthropic x-api-key."""
    return anthropic_api_key(
        req, API_KEY, validator=auth_manager.validate_api_key
    )


STATIC_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "static")
register_ide_ui_routes(
    app,
    auth_manager,
    STATIC_DIR,
    key_prefix="sk-nim",
    default_model=MODEL_NAME,
)


def ensure_system_message(messages):
    """Prepend coding system prompt when the client did not supply one."""
    if not messages or messages[0].get("role") != "system":
        return [{"role": "system", "content": CODING_SYSTEM_PROMPT}] + list(messages)
    return list(messages)


def merge_with_memory(conversation_id, messages, max_tokens, context_window=None):
    """
    Merge client messages with server-side conversation memory and trim
    to CONTEXT_WINDOW, reserving room for the completion.
    """
    messages = ensure_system_message(messages)
    window = context_window or CONTEXT_WINDOW
    original_window = conversation_memory.context_window
    conversation_memory.context_window = window
    try:
        if conversation_id:
            stored = conversation_memory.get(conversation_id)
            if stored:
                # Prefer full client history when it is longer; otherwise extend memory
                if len(messages) <= len(stored):
                    # Client may only send the latest turn — append new user msgs
                    known = {(m.get("role"), m.get("content")) for m in stored}
                    merged = list(stored)
                    for msg in messages:
                        key = (msg.get("role"), msg.get("content"))
                        if key not in known and msg.get("role") != "system":
                            merged.append(
                                {"role": msg["role"], "content": msg.get("content", "")}
                            )
                    messages = merged

        trimmed = conversation_memory.trim_to_context(
            messages,
            reserve_for_response=max_tokens,
        )

        if conversation_id:
            conversation_memory.set(conversation_id, trimmed)

        return trimmed
    finally:
        conversation_memory.context_window = original_window


def remember_exchange(conversation_id, messages, assistant_content):
    """Persist the latest user + assistant turn into conversation memory."""
    if not conversation_id or not assistant_content:
        return

    # Start from the trimmed prompt we just used
    history = list(messages)
    history.append({"role": "assistant", "content": assistant_content})
    conversation_memory.set(conversation_id, history)

    # Best-effort durable log (non-fatal if DB fails)
    try:
        # Use a stable numeric id derived from conversation string when possible
        conv_key = abs(hash(conversation_id)) % (10**9)
        chat_history.add_message(conv_key, "assistant", assistant_content)
    except Exception:
        pass


def _legacy_upstream_chat(
    messages, temperature, max_tokens, stream, model_name, extra=None
):
    """Single-backend NIM path (Switchyard disabled).

    When stream=True, returns a live requests.Response (SSE) that the caller
    must proxy; when stream=False, returns the parsed OpenAI JSON body.
    `extra` may include tools / tool_choice for IDE agent loops.
    """
    backend = CLUSTER.next_backend() or NIM_API_URL
    original_tools = (extra or {}).get("tools") if isinstance(extra, dict) else None
    try:
        if stream:
            upstream = post_chat_stream(
                backend,
                messages,
                model=model_name,
                temperature=temperature,
                max_tokens=max_tokens,
                timeout=float(REQUEST_TIMEOUT),
                extra=extra,
            )
            CLUSTER.backend_pool.mark_success(backend)
            return upstream

        send_messages = messages
        send_extra = extra
        if extra_has_tools(extra) and is_backend_tool_unsupported(backend):
            send_messages, send_extra = inject_prompt_tools_fallback(messages, extra)

        effective_mt = clamp_max_tokens_for_backend(
            backend, max_tokens, send_messages, send_extra
        )
        nim_payload = {
            "model": model_name,
            "messages": send_messages,
            "temperature": temperature,
            "max_tokens": effective_mt,
            "stream": False,
        }
        if send_extra:
            nim_payload.update(send_extra)
            nim_payload["max_tokens"] = effective_mt
            nim_payload["stream"] = False
        response = requests.post(backend, json=nim_payload, timeout=REQUEST_TIMEOUT)
        try:
            response.raise_for_status()
        except Exception as exc:
            retry_mt = clamped_max_tokens_from_upstream_error(
                exc,
                effective_mt,
                messages=send_messages,
                extra=send_extra,
                backend_key=backend,
            )
            if retry_mt is not None and retry_mt < effective_mt:
                nim_payload["max_tokens"] = retry_mt
                response = requests.post(
                    backend, json=nim_payload, timeout=REQUEST_TIMEOUT
                )
                try:
                    response.raise_for_status()
                except Exception as retry_exc:
                    exc = retry_exc
                else:
                    CLUSTER.backend_pool.mark_success(backend)
                    return apply_prompt_tool_calls_to_completion(
                        response.json(), tools=original_tools
                    )
            if is_tool_unsupported_error(exc=exc) and extra_has_tools(send_extra):
                record_backend_tool_unsupported(backend)
                fb_messages, cleaned = inject_prompt_tools_fallback(messages, extra)
                fallback_payload = {
                    "model": model_name,
                    "messages": fb_messages,
                    "temperature": temperature,
                    "max_tokens": clamp_max_tokens_for_backend(
                        backend, nim_payload["max_tokens"], fb_messages, cleaned
                    ),
                    "stream": False,
                }
                if cleaned:
                    fallback_payload.update(cleaned)
                    fallback_payload["stream"] = False
                response = requests.post(
                    backend, json=fallback_payload, timeout=REQUEST_TIMEOUT
                )
                try:
                    response.raise_for_status()
                except Exception as fallback_exc:
                    retry_mt2 = clamped_max_tokens_from_upstream_error(
                        fallback_exc,
                        fallback_payload["max_tokens"],
                        messages=fb_messages,
                        extra=cleaned,
                        backend_key=backend,
                    )
                    if retry_mt2 is not None and retry_mt2 < fallback_payload["max_tokens"]:
                        fallback_payload["max_tokens"] = retry_mt2
                        response = requests.post(
                            backend, json=fallback_payload, timeout=REQUEST_TIMEOUT
                        )
                        response.raise_for_status()
                    else:
                        raise
            else:
                raise
        CLUSTER.backend_pool.mark_success(backend)
        return apply_prompt_tool_calls_to_completion(
            response.json(), tools=original_tools
        )
    except Exception:
        CLUSTER.backend_pool.mark_failure(backend)
        raise



@app.route("/v1/models", methods=["GET"])
def list_models():
    """List available models (OpenAI compatible)"""
    if not verify_api_key(request):
        return jsonify({"error": "Invalid API key"}), 401

    if SY_CFG.enabled:
        payload = SY_ROUTER.list_models_payload()
        # Ensure created timestamps
        for item in payload.get("data", []):
            item.setdefault("created", int(datetime.now().timestamp()))
            annotate_model_entry(item, route=item.get("root") == "switchyard-route")
        return jsonify(payload)

    return jsonify(
        {
            "object": "list",
            "data": [
                annotate_model_entry(
                    {
                        "id": MODEL_NAME,
                        "object": "model",
                        "created": int(datetime.now().timestamp()),
                        "owned_by": "nim",
                        "context_window": CONTEXT_WINDOW,
                        "max_tokens": DEFAULT_MAX_TOKENS,
                    }
                )
            ],
        }
    )


@app.route("/v1/chat/completions", methods=["POST"])
def chat_completions():
    """Handle chat completions (OpenAI compatible)"""
    if not verify_api_key(request):
        return jsonify({"error": "Invalid API key"}), 401

    data = request.json or {}
    messages = data.get("messages", [])
    requested_model = data.get("model") or MODEL_NAME
    tools = data.get("tools")
    passthrough_extra = build_passthrough_extra(data)
    preserve = should_preserve_client_transcript(tools, messages)
    conversation_id = stable_session_id(
        header_id=request.headers.get("X-Conversation-ID"),
        conversation_id=data.get("conversation_id") or data.get("session_id"),
        messages=messages,
        user=data.get("user"),
    )

    # Per-model context when Switchyard selects a specific tier
    ctx_window = CONTEXT_WINDOW
    if SY_CFG.enabled:
        spec = SY_ROUTER.resolve_spec(requested_model)
        if spec is None and SY_CFG.weak():
            spec = SY_CFG.weak()
        if spec:
            ctx_window = spec.context_window or CONTEXT_WINDOW
    max_tokens = resolve_max_tokens(data, DEFAULT_MAX_TOKENS, cap=ctx_window - 512)
    temperature = data.get("temperature", DEFAULT_TEMPERATURE)
    stream = data.get("stream", False)

    # Tool / vision turns: the client owns the transcript.
    if preserve:
        messages = apply_ide_tool_nudge(list(messages or []), tools)
    else:
        messages = merge_with_memory(
            conversation_id, messages, max_tokens, context_window=ctx_window
        )

    # Response cache (skip streaming and any tool-protocol turns)
    cache_model = requested_model or MODEL_NAME
    if SY_CFG.enabled:
        cache_model = f"sy:{SY_CFG.strategy}:{cache_model}"
    cache_key = None
    if not should_skip_response_cache(tools, messages, stream=bool(stream)):
        cache_key = response_cache.make_key(
            cache_model, messages, temperature, max_tokens
        )
        cached = response_cache.get(cache_key)
        if cached is not None:
            result = copy.deepcopy(cached)
            result["cached"] = True
            return jsonify(result)

    try:
        if stream:
            # Cline / Cursor send stream=true. Prefer live upstream SSE when the
            # serving target is known; synthesize SSE only when escalation must
            # buffer weak+judge before committing a reply.
            def _on_complete(text: str) -> None:
                remember_exchange(conversation_id, messages, text)

            if SY_CFG.enabled:
                outcome = SY_ROUTER.chat_completions_stream(
                    messages,
                    requested_model=requested_model,
                    temperature=float(temperature),
                    max_tokens=int(max_tokens),
                    session_id=conversation_id or "default",
                    extra=passthrough_extra or None,
                )
                if outcome.is_live_stream and outcome.upstream is not None:
                    return tag_anthropic_upstream(
                        flask_sse_from_upstream(outcome.upstream, on_complete=_on_complete),
                        outcome.upstream,
                    )
                result = outcome.completion or {
                    "choices": [
                        {
                            "message": {"content": outcome.assistant_text or ""},
                            "finish_reason": "stop",
                        }
                    ]
                }
                if outcome.assistant_text:
                    remember_exchange(
                        conversation_id, messages, outcome.assistant_text
                    )
                model_out = (
                    (outcome.served.id if outcome.served else None)
                    or (result.get("model") if isinstance(result, dict) else None)
                    or requested_model
                    or MODEL_NAME
                )
                return tag_anthropic_completion(
                    flask_sse_from_completion(
                        result if isinstance(result, dict) else result,
                        model=model_out,
                    ),
                    result if isinstance(result, dict) else {},
                )

            upstream = _legacy_upstream_chat(
                messages,
                temperature,
                max_tokens,
                True,
                MODEL_NAME,
                extra=passthrough_extra or None,
            )
            return tag_anthropic_upstream(
                flask_sse_from_upstream(upstream, on_complete=_on_complete),
                upstream,
            )

        if SY_CFG.enabled:
            result, assistant_content, _served = SY_ROUTER.chat_completions(
                messages,
                requested_model=requested_model,
                temperature=float(temperature),
                max_tokens=int(max_tokens),
                session_id=conversation_id or "default",
                stream=False,
                extra=passthrough_extra or None,
            )
            if assistant_content and not preserve:
                remember_exchange(conversation_id, messages, assistant_content)
        else:
            result = _legacy_upstream_chat(
                messages,
                temperature,
                max_tokens,
                False,
                MODEL_NAME,
                extra=passthrough_extra or None,
            )
            try:
                assistant_content = message_content_for_memory(result)
                if assistant_content and not preserve:
                    remember_exchange(conversation_id, messages, assistant_content)
            except (KeyError, IndexError, TypeError):
                pass

        if cache_key is not None:
            response_cache.set(cache_key, result)

        if isinstance(result, dict):
            result = dict(result)
            result["cached"] = False
        return jsonify(result)

    except Exception as e:
        body, status = openai_error_from_upstream(e, fallback_code="nim_error")
        return jsonify(body), status


@app.route("/v1/messages", methods=["POST"])
def anthropic_messages():
    """Anthropic Messages API. Same inference path as /v1/chat/completions."""
    if not verify_api_key(request):
        return jsonify({"type": "error", "error": {"type": "authentication_error", "message": "Invalid API key"}}), 401
    return messages_response(request, _unwrap_chat, default_model=MODEL_NAME)


def _unwrap_chat(openai_body):
    """Run the OpenAI handler and return a dict or a tagged stream response."""
    from shared.backends.anthropic_flask import extract_api_key

    caller_key = extract_api_key(request) or API_KEY
    with app.test_request_context(
        "/v1/chat/completions",
        method="POST",
        json=openai_body,
        headers={"Authorization": f"Bearer {caller_key}"},
    ):
        result = chat_completions()
    response, status = result if isinstance(result, tuple) else (result, getattr(result, "status_code", 200))
    if status and status >= 400:
        raise RuntimeError(_response_error_text(response))
    if getattr(response, "mimetype", "") == "text/event-stream":
        return response
    data = response.get_json(silent=True)
    if not isinstance(data, dict):
        raise RuntimeError("Upstream returned an empty completion")
    if data.get("error"):
        err = data["error"]
        raise RuntimeError(err.get("message") if isinstance(err, dict) else str(err))
    return data


def _response_error_text(response) -> str:
    data = response.get_json(silent=True) if hasattr(response, "get_json") else None
    if isinstance(data, dict):
        err = data.get("error")
        if isinstance(err, dict):
            return str(err.get("message") or err)
        return str(data)
    return "Upstream chat completion failed"


@app.route("/v1/messages/count_tokens", methods=["POST"])
def anthropic_count_tokens():
    if not verify_api_key(request):
        return jsonify({"type": "error", "error": {"type": "authentication_error", "message": "Invalid API key"}}), 401
    return count_tokens_response(request)




@app.route("/v1/completions", methods=["POST"])
def completions():
    """Handle text completions (OpenAI compatible)"""
    if not verify_api_key(request):
        return jsonify({"error": "Invalid API key"}), 401

    data = request.json or {}
    prompt = data.get("prompt", "")
    temperature = data.get("temperature", DEFAULT_TEMPERATURE)
    max_tokens = int(data.get("max_tokens", DEFAULT_MAX_TOKENS))
    max_tokens = max(1, min(max_tokens, CONTEXT_WINDOW - 512))
    requested_model = data.get("model") or MODEL_NAME
    conversation_id = (
        request.headers.get("X-Conversation-ID")
        or data.get("user")
        or data.get("conversation_id")
        or "completion"
    )

    messages = [
        {"role": "system", "content": CODING_SYSTEM_PROMPT},
        {"role": "user", "content": prompt},
    ]
    messages = conversation_memory.trim_to_context(
        messages, reserve_for_response=max_tokens
    )

    cache_model = requested_model or MODEL_NAME
    if SY_CFG.enabled:
        cache_model = f"sy:{SY_CFG.strategy}:{cache_model}"
    cache_key = response_cache.make_key(
        cache_model, messages, temperature, max_tokens, extra={"mode": "completion"}
    )
    cached = response_cache.get(cache_key)
    if cached is not None:
        result = copy.deepcopy(cached)
        result["cached"] = True
        return jsonify(result)

    try:
        if SY_CFG.enabled:
            nim_response, text, served = SY_ROUTER.chat_completions(
                messages,
                requested_model=requested_model,
                temperature=float(temperature),
                max_tokens=int(max_tokens),
                session_id=conversation_id,
            )
            model_out = (served.id if served else None) or requested_model or MODEL_NAME
        else:
            nim_response = _legacy_upstream_chat(
                messages, temperature, max_tokens, False, MODEL_NAME
            )
            text = nim_response["choices"][0]["message"]["content"]
            model_out = MODEL_NAME

        completion_response = {
            "id": nim_response.get(
                "id", "cmpl-" + str(int(datetime.now().timestamp()))
            ),
            "object": "text_completion",
            "created": nim_response.get(
                "created", int(datetime.now().timestamp())
            ),
            "model": model_out,
            "choices": [
                {
                    "text": text,
                    "index": 0,
                    "finish_reason": (
                        nim_response.get("choices", [{}])[0].get("finish_reason", "stop")
                        if isinstance(nim_response.get("choices"), list)
                        else "stop"
                    ),
                }
            ],
            "usage": nim_response.get("usage", {}),
            "cached": False,
        }
        if isinstance(nim_response, dict) and nim_response.get("switchyard"):
            completion_response["switchyard"] = nim_response["switchyard"]

        response_cache.set(cache_key, completion_response)
        return jsonify(completion_response)

    except Exception as e:
        return (
            jsonify(
                {
                    "error": {
                        "message": str(e),
                        "type": "server_error",
                        "code": "nim_error",
                    }
                }
            ),
            500,
        )


@app.route("/health", methods=["GET"])
def health():
    """Health check endpoint (includes multi-node identity)"""
    return jsonify(
        CLUSTER.health(
            model=MODEL_NAME,
            context_window=CONTEXT_WINDOW,
            max_tokens=DEFAULT_MAX_TOKENS,
            temperature=DEFAULT_TEMPERATURE,
            cache=response_cache.stats(),
            memory=conversation_memory.stats(),
            switchyard=SY_ROUTER.health_block(),
        )
    )


@app.route("/v1/cache", methods=["DELETE"])
def clear_cache():
    """Clear response cache (and optionally conversation memory)."""
    if not verify_api_key(request):
        return jsonify({"error": "Invalid API key"}), 401

    clear_memory = request.args.get("memory", "false").lower() in (
        "1",
        "true",
        "yes",
    )
    response_cache.clear()
    if clear_memory:
        conversation_memory.clear()
        session_arg = request.args.get("session")
        if SY_ROUTER.escalation and session_arg:
            SY_ROUTER.escalation.reset_session(session_arg)

    return jsonify(
        {
            "status": "cleared",
            "memory_cleared": clear_memory,
            "cache": response_cache.stats(),
            "memory": conversation_memory.stats(),
            "switchyard": SY_ROUTER.health_block(),
        }
    )


@app.route("/v1/switchyard/session", methods=["DELETE"])
def reset_switchyard_session():
    """Reset escalation latch/streak for a conversation session."""
    if not verify_api_key(request):
        return jsonify({"error": "Invalid API key"}), 401
    if not SY_CFG.enabled or not SY_ROUTER.escalation:
        return jsonify({"error": "Escalation router not active"}), 400
    data = request.json or {}
    session_id = (
        request.headers.get("X-Conversation-ID")
        or data.get("session_id")
        or data.get("conversation_id")
        or request.args.get("session")
        or "default"
    )
    SY_ROUTER.escalation.reset_session(session_id)
    return jsonify({"status": "reset", "session_id": session_id})


if __name__ == "__main__":
    print("Starting NIM IDE Assistant")
    print(f"Model: {MODEL_NAME}")
    print(f"API Key: {API_KEY}")
    print(f"Max Tokens: {DEFAULT_MAX_TOKENS}")
    print(f"Temperature: {DEFAULT_TEMPERATURE}")
    print(f"Context Window: {CONTEXT_WINDOW}")
    print(f"Cache Enabled: {CACHE_ENABLED} (size={CACHE_MAX_SIZE}, ttl={CACHE_TTL_SECONDS}s)")
    print(f"Conversation Memory: max {MEMORY_MAX_CONVERSATIONS} sessions")
    if SY_CFG.enabled:
        print(
            f"Switchyard: ON  strategy={SY_CFG.strategy}  route_id={SY_CFG.route_id}  "
            f"models={len(SY_CFG.models)}"
        )
        for m in SY_CFG.models:
            print(
                f"  - [{m.role}] {m.name} id={m.id} "
                f"backend={m.chat_url() or '(local/fallback)'} "
                f"deploy={m.deployment.to_dict()}"
            )
    else:
        print("Switchyard: OFF (set SWITCHYARD_ENABLED=true or configure models)")
    base = MN_CFG.public_url or f"http://localhost:{MN_CFG.node_port or 8080}"
    print("\nConfigure your IDE with:")
    print(f"  Base URL: {base}/v1")
    print(f"  API Key: {API_KEY}")
    if SY_CFG.enabled:
        print(f"  Model (route): {SY_CFG.route_id}")
        for m in SY_CFG.selectable_models():
            print(f"  Model (direct): {m.id}")
    else:
        print(f"  Model: {MODEL_NAME}")
    run_flask_app(app, MN_CFG, default_port=8080, debug=not MN_CFG.enabled)
