"""Lightweight tests for web search + tool_calls SSE (no network)."""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from shared.tools.web_search import extract_search_query, parse_ddg_html
from shared.backends.streaming import completion_to_sse_chunks
from shared.backends.anthropic_convert import anthropic_to_openai, strip_reasoning_content
from shared.backends.anthropic_response import openai_to_anthropic, repair_tool_input
from shared.backends.anthropic_stream import iter_openai_sse_as_anthropic
from shared.backends.openai_tools import (
    apply_ide_tool_nudge,
    build_passthrough_extra,
    build_tools_extra,
    clamp_max_tokens_for_backend,
    clamped_max_tokens_from_upstream_error,
    clear_backend_context_limits,
    extra_has_tools,
    get_backend_context_limit,
    is_tool_continuation,
    is_tool_unsupported_error,
    openai_error_from_upstream,
    parse_upstream_context_overflow,
    request_has_tools,
    resolve_max_tokens,
    should_bypass_memory_merge,
    should_preserve_client_transcript,
    stable_session_id,
    strip_tools_from_extra,
)
from shared.deploy.config import load_deploy_config
from shared.deploy.compose_gen import _nim_service_lines, _vllm_service_lines
from shared.deploy.engines import (
    default_reasoning_parser,
    default_tool_call_parser,
    prefers_model_free_nim,
)


def test_extract_search_query():
    assert extract_search_query("search the web for python 3.13") == "python 3.13"
    assert extract_search_query("/search nvidia nim") == "nvidia nim"
    assert extract_search_query("look up flask streaming") == "flask streaming"
    assert extract_search_query("hello there") is None


def test_parse_ddg_html():
    html = (
        '<div class="result">'
        '<a class="result__a" href="https://example.com/a">Alpha</a>'
        '<div class="result__snippet">Snippet A</div></div>'
    )
    rows = parse_ddg_html(html)
    assert len(rows) == 1
    assert rows[0].url == "https://example.com/a"
    assert "Alpha" in rows[0].title


def test_tools_extra_and_nudge():
    tools = [{"type": "function", "function": {"name": "read_file"}}]
    assert request_has_tools(tools)
    extra = build_tools_extra(tools, "auto", None)
    assert extra["tools"] == tools
    assert extra["tool_choice"] == "auto"
    msgs = [{"role": "user", "content": "what does this code do?"}]
    out = apply_ide_tool_nudge(msgs, tools, enabled=True)
    assert out[0]["role"] == "system"
    assert "IDE coding agent" in out[0]["content"]
    untouched = apply_ide_tool_nudge(msgs, tools, enabled=False)
    assert untouched == msgs
    assert should_bypass_memory_merge(tools, msgs)


def test_passthrough_extra_keeps_unknown_fields():
    body = {
        "model": "switchyard",
        "messages": [{"role": "user", "content": "hi"}],
        "stream": True,
        "max_tokens": 128,
        "tools": [{"type": "function", "function": {"name": "read_file"}}],
        "tool_choice": "auto",
        "stream_options": {"include_usage": True},
        "reasoning_effort": "low",
        "metadata": {"task": "1"},
    }
    extra = build_passthrough_extra(body)
    assert "model" not in extra and "messages" not in extra and "stream" not in extra
    assert extra["tools"][0]["function"]["name"] == "read_file"
    assert extra["stream_options"]["include_usage"] is True
    assert extra["reasoning_effort"] == "low"
    assert extra["metadata"] == {"task": "1"}
    assert resolve_max_tokens({"max_completion_tokens": 50}, 10, cap=1000) == 50


def test_preserve_transcript_and_continuation():
    image = [{"role": "user", "content": [{"type": "image_url", "image_url": {"url": "x"}}]}]
    assert should_preserve_client_transcript(None, image)
    loop = [
        {"role": "user", "content": "fix it"},
        {"role": "assistant", "tool_calls": [{"id": "c1"}]},
        {"role": "tool", "tool_call_id": "c1", "content": "ok"},
    ]
    assert is_tool_continuation(loop)
    fresh = loop + [{"role": "user", "content": "now write tests"}]
    assert not is_tool_continuation(fresh)
    sid = stable_session_id(messages=[{"role": "system", "content": "agent prompt"}])
    assert sid.startswith("sys:")
    assert stable_session_id(user="missing") != "default"


class _Resp:
    def __init__(self, status, payload):
        self.status_code = status
        self._payload = payload

    def json(self):
        return self._payload


class _UpstreamExc(Exception):
    def __init__(self, message: str, response: _Resp):
        super().__init__(message)
        self.response = response


def test_context_length_error_mapping():
    exc = _UpstreamExc(
        "boom",
        _Resp(
            400,
            {"error": {"message": "This model's maximum context length is 8192 tokens."}},
        ),
    )
    body, status = openai_error_from_upstream(exc)
    assert status == 400
    assert body["error"]["code"] == "context_length_exceeded"


def test_sse_tool_calls():
    result = {
        "id": "chatcmpl-1",
        "created": 1,
        "model": "test",
        "choices": [
            {
                "finish_reason": "tool_calls",
                "message": {
                    "role": "assistant",
                    "content": None,
                    "tool_calls": [
                        {
                            "id": "call_1",
                            "type": "function",
                            "function": {
                                "name": "read_file",
                                "arguments": "{\"path\": \"a.py\"}",
                            },
                        }
                    ],
                    "reasoning_content": "look at the file first",
                },
            }
        ],
        "usage": {"prompt_tokens": 3, "completion_tokens": 1, "total_tokens": 4},
    }
    lines = list(completion_to_sse_chunks(result, model="test"))
    blob = "".join(lines)
    assert "tool_calls" in blob
    assert "read_file" in blob
    assert "reasoning_content" in blob
    assert "prompt_tokens" in blob
    assert "data: [DONE]" in blob
    found = False
    for line in lines:
        if line.startswith("data: ") and "[DONE]" not in line:
            obj = json.loads(line[6:])
            delta = (obj.get("choices") or [{}])[0].get("delta") or {}
            if delta.get("tool_calls"):
                found = True
    assert found, blob


def test_thinking_round_trip_and_caller_stays_off_openai():
    body = {
        "model": "claude-sonnet",
        "max_tokens": 64,
        "messages": [{
            "role": "assistant",
            "content": [
                {"type": "thinking", "thinking": "check the file", "signature": "sig"},
                {"type": "redacted_thinking", "data": "secret"},
                {
                    "type": "tool_use",
                    "id": "toolu_1",
                    "name": "read_file",
                    "input": {"path": "a.py"},
                    "caller": {"type": "direct"},
                },
            ],
        }],
    }
    openai = anthropic_to_openai(body)
    msg = openai["messages"][0]
    assert msg["reasoning_content"] == "check the file"
    assert msg["content"] is None
    assert "signature" not in json.dumps(openai)
    assert "caller" not in json.dumps(openai)
    assert "redacted" not in json.dumps(openai)
    assert msg["tool_calls"][0]["function"]["name"] == "read_file"

    out = openai_to_anthropic({
        "id": "chatcmpl-1",
        "choices": [{
            "finish_reason": "tool_calls",
            "message": {
                "role": "assistant",
                "content": "<think>inline</think>done",
                "reasoning_content": "from the field",
                "tool_calls": [{
                    "id": "call_1",
                    "type": "function",
                    "function": {"name": "read_file", "arguments": "{\"path\": \"a.py\"}"},
                }],
            },
        }],
    }, requested_model="claude-sonnet")
    kinds = [b["type"] for b in out["content"]]
    assert kinds == ["thinking", "text", "tool_use"]
    assert out["content"][0]["thinking"] == "from the field"
    assert "signature" not in out["content"][0]
    assert out["content"][1]["text"] == "done"
    assert out["content"][2]["caller"] == {"type": "direct"}
    assert out["stop_reason"] == "tool_use"


def test_truncated_tool_json_keeps_siblings():
    cut = '{"path": "a.py", "note": "hel'
    assert repair_tool_input(cut) == {"path": "a.py", "note": "hel"}
    assert repair_tool_input('{"items": [1, 2') == {"items": [1, 2]}
    assert repair_tool_input("{not json") is None

    out = openai_to_anthropic({
        "choices": [{
            "finish_reason": "length",
            "message": {
                "content": None,
                "tool_calls": [
                    {
                        "id": "call_ok",
                        "function": {"name": "read_file", "arguments": "{\"path\": \"a.py\"}"},
                    },
                    {
                        "id": "call_cut",
                        "function": {"name": "write", "arguments": '{"path": "b.py", "text": "hi'},
                    },
                    {
                        "id": "call_dead",
                        "function": {"name": "bash", "arguments": "{not json"},
                    },
                ],
            },
        }],
    }, requested_model="claude-sonnet")
    uses = [b for b in out["content"] if b["type"] == "tool_use"]
    assert [b["name"] for b in uses] == ["read_file", "write"]
    assert uses[1]["input"] == {"path": "b.py", "text": "hi"}
    assert all(b["caller"]["type"] == "direct" for b in uses)
    assert out["stop_reason"] == "tool_use"
    assert not any(b.get("input") == {} and b["name"] == "bash" for b in uses)

    none = openai_to_anthropic({
        "choices": [{
            "finish_reason": "length",
            "message": {
                "content": "",
                "tool_calls": [{
                    "id": "call_dead",
                    "function": {"name": "bash", "arguments": "{not json"},
                }],
            },
        }],
    }, requested_model="claude-sonnet")
    assert none["stop_reason"] == "max_tokens"
    assert not any(b["type"] == "tool_use" for b in none["content"])

    finished = openai_to_anthropic({
        "choices": [{
            "finish_reason": "tool_calls",
            "message": {
                "content": None,
                "tool_calls": [{
                    "id": "call_dead",
                    "function": {"name": "bash", "arguments": "{not json"},
                }],
            },
        }],
    }, requested_model="claude-sonnet")
    assert finished["stop_reason"] == "end_turn"
    assert "bash" in finished["content"][-1]["text"]
    stripped = strip_reasoning_content({
        "messages": [{"role": "assistant", "content": "x", "reasoning_content": "y"}]
    })
    assert "reasoning_content" not in stripped["messages"][0]


def test_stream_recovers_cut_json_without_relabeling():
    lines = [
        'data: ' + json.dumps({
            "choices": [{
                "delta": {"reasoning_content": "plan"},
                "finish_reason": None,
            }]
        }),
        'data: ' + json.dumps({
            "choices": [{
                "delta": {"tool_calls": [{
                    "index": 0,
                    "id": "call_1",
                    "function": {"name": "write", "arguments": '{"path": "a.py"'},
                }]},
                "finish_reason": "tool_calls",
            }]
        }),
        "data: [DONE]",
    ]
    blob = "".join(iter_openai_sse_as_anthropic(iter(lines), requested_model="claude-sonnet"))
    assert "thinking_delta" in blob
    assert '"caller": {"type": "direct"}' in blob or '"caller":{"type":"direct"}' in blob
    assert "a.py" in blob
    assert '"stop_reason": "tool_use"' in blob
    assert "max_tokens" not in blob


def test_model_free_nim_and_vllm_tool_parser():
    # SGLang Model-Free NIM is selected by default for qwen/qwen2.5-coder-32b-instruct
    nim_cfg = load_deploy_config("nim", model_id="qwen/qwen2.5-coder-32b-instruct")
    assert nim_cfg.model_free_nim()
    assert nim_cfg.vllm_max_model_len == 1048576
    assert "sglang-model-free-nim" in nim_cfg.image
    assert nim_cfg.nim_model_path == "hf://Qwen/Qwen2.5-Coder-32B-Instruct"
    assert nim_cfg.nim_served_model_name == "qwen/qwen2.5-coder-32b-instruct"
    assert nim_cfg.tool_call_parser == "qwen25"
    nim_yaml = "\n".join(_nim_service_lines(nim_cfg, "nim-0", ["0"], 8000))
    assert 'NIM_MODEL_PATH: "hf://Qwen/Qwen2.5-Coder-32B-Instruct"' in nim_yaml
    assert 'NIM_SERVED_MODEL_NAME: "qwen/qwen2.5-coder-32b-instruct"' in nim_yaml
    assert 'NIM_MAX_MODEL_LEN: "1048576"' in nim_yaml
    assert 'NIM_PASSTHROUGH_ARGS: "--tool-call-parser qwen25"' in nim_yaml
    assert "--enable-auto-tool-choice" not in nim_yaml

    # vLLM Model-Free NIM adds --enable-auto-tool-choice + hermes parser
    vllm_nim_cfg = load_deploy_config(
        "nim",
        model_id="qwen/qwen2.5-coder-32b-instruct",
        image="nvcr.io/nim/nvidia/vllm-model-free-nim:latest",
    )
    assert vllm_nim_cfg.tool_call_parser == "hermes"
    vllm_nim_yaml = "\n".join(_nim_service_lines(vllm_nim_cfg, "nim-0", ["0"], 8000))
    assert (
        'NIM_PASSTHROUGH_ARGS: "--enable-auto-tool-choice --tool-call-parser hermes"'
        in vllm_nim_yaml
    )

    # Community vLLM adds --enable-auto-tool-choice and --tool-call-parser hermes
    vllm_cfg = load_deploy_config("vllm", model_id="Qwen/Qwen2.5-Coder-32B-Instruct")
    assert vllm_cfg.vllm_max_model_len == 1048576
    assert vllm_cfg.tool_call_parser == "hermes"
    vllm_yaml = "\n".join(_vllm_service_lines(vllm_cfg, "vllm-0", ["0"], 8000))
    assert '"--max-model-len"' in vllm_yaml
    assert '"1048576"' in vllm_yaml
    assert '"--enable-auto-tool-choice"' in vllm_yaml
    assert '"--tool-call-parser"' in vllm_yaml
    assert '"hermes"' in vllm_yaml

    # Other open-weight families: Model-Free NIM preference + tool & reasoning parsers
    for mid in (
        "moonshotai/Kimi-K3",
        "Qwen/Qwen3-32B",
        "mistralai/Devstral-Small-2505",
        "deepseek-ai/DeepSeek-Coder-V2-Instruct",
        "nvidia/llama-3.3-nemotron-super-49b-v1",
        "openai/gpt-oss-120b",
        "THUDM/glm-4-9b-chat",
        "ibm-granite/granite-3.1-8b-instruct",
    ):
        assert prefers_model_free_nim(mid), mid

    assert default_tool_call_parser("vllm", "qwen/qwen3-coder-480b-a35b-instruct") == "qwen3_coder"
    assert default_tool_call_parser("sglang", "qwen/qwen3-coder-480b-a35b-instruct") == "qwen25"
    assert default_tool_call_parser("vllm", "meta-llama/Llama-3.3-70B-Instruct") == "llama3_json"
    assert default_tool_call_parser("sglang", "meta-llama/Llama-3.3-70B-Instruct") == "llama3"
    assert default_tool_call_parser("vllm", "moonshotai/Kimi-K3") == "kimi_k2"
    assert default_tool_call_parser("sglang", "moonshotai/Kimi-K3") == "kimi_k2"
    assert default_tool_call_parser("vllm", "deepseek-ai/DeepSeek-R1") == "deepseek_v3"
    assert default_tool_call_parser("sglang", "deepseek-ai/DeepSeek-R1") == "deepseekv3"
    assert default_tool_call_parser("vllm", "mistralai/Devstral-Small-2505") == "mistral"
    assert default_tool_call_parser("vllm", "openai/gpt-oss-120b") == "openai"
    assert default_tool_call_parser("sglang", "openai/gpt-oss-120b") == "gpt-oss"
    assert default_tool_call_parser("vllm", "THUDM/glm-4-9b-chat") == "glm4"
    assert default_tool_call_parser("vllm", "ibm-granite/granite-3.1-8b-instruct") == "granite"
    assert default_tool_call_parser("sglang", "ibm-granite/granite-3.1-8b-instruct") == "pythonic"

    # Reasoning parsers for thinking models
    assert default_reasoning_parser("vllm", "deepseek-ai/DeepSeek-R1") == "deepseek_r1"
    assert default_reasoning_parser("sglang", "deepseek-ai/DeepSeek-R1") == "deepseek-r1"
    assert default_reasoning_parser("vllm", "Qwen/Qwen3-32B") == "qwen3"
    assert default_reasoning_parser("vllm", "Qwen/Qwen3-Coder-30B-A3B-Instruct") == ""
    r1_cfg = load_deploy_config("vllm", model_id="deepseek-ai/DeepSeek-R1")
    assert r1_cfg.tool_call_parser == "deepseek_v3"
    assert r1_cfg.reasoning_parser == "deepseek_r1"
    r1_yaml = "\n".join(_vllm_service_lines(r1_cfg, "vllm-0", ["0"], 8000))
    assert '"--reasoning-parser"' in r1_yaml
    assert '"deepseek_r1"' in r1_yaml


def test_tool_unsupported_error_and_escalation_fallback():
    err_msg = (
        "Tool use has not been enabled, because it is unsupported by "
        "qwen/qwen2.5-coder-32b-instruct."
    )
    exc = _UpstreamExc(
        "400 Bad Request",
        _Resp(
            400,
            {
                "object": "error",
                "message": err_msg,
                "type": "BadRequestError",
                "param": None,
                "code": 400,
            },
        ),
    )
    assert is_tool_unsupported_error(exc=exc)
    body, status = openai_error_from_upstream(exc)
    assert status == 400
    assert "Model-Free NIM" in body["error"]["message"]

    extra = {
        "tools": [{"type": "function", "function": {"name": "read_file"}}],
        "tool_choice": "auto",
        "top_p": 0.9,
    }
    assert extra_has_tools(extra)
    stripped = strip_tools_from_extra(extra)
    assert stripped == {"top_p": 0.9}
    assert not extra_has_tools(stripped)
    assert strip_tools_from_extra({"tools": extra["tools"]}) is None


def test_upstream_context_overflow_clamping():
    clear_backend_context_limits()
    err_msg = (
        "This model's maximum context length is 32768 tokens. "
        "However, you requested 33653 tokens (885 in the messages, 32768 in the completion). "
        "Please reduce the length of the messages or completion."
    )
    exc = _UpstreamExc(
        "400 Bad Request",
        _Resp(
            400,
            {
                "error": {
                    "message": err_msg,
                    "type": "invalid_request_error",
                    "code": "context_length_exceeded",
                }
            },
        ),
    )
    parsed = parse_upstream_context_overflow(exc=exc)
    assert parsed == (32768, 885, 32768)

    backend_url = "http://nim-server.model-serving.svc:8000/v1/chat/completions"
    clamped = clamped_max_tokens_from_upstream_error(
        exc,
        32768,
        backend_key=backend_url,
    )
    # 32768 - 885 - 64 (safety margin) == 31819
    assert clamped == 31819
    assert get_backend_context_limit(backend_url) == 32768

    # Subsequent requests to the same backend pre-clamp max_tokens=32768 below 32768
    pre_clamped = clamp_max_tokens_for_backend(
        backend_url,
        32768,
        messages=[{"role": "user", "content": "hello world " * 200}],
    )
    assert pre_clamped < 32768

    # Genuine prompt overflow (prompt alone >= max_context) must NOT clamp, so
    # context_length_exceeded still reaches the IDE client for compaction.
    prompt_overflow_exc = _UpstreamExc(
        "400 Bad Request",
        _Resp(
            400,
            {
                "error": {
                    "message": (
                        "This model's maximum context length is 32768 tokens. "
                        "However, you requested 41192 tokens (33000 in the messages, 8192 in the completion)."
                    )
                }
            },
        ),
    )
    assert clamped_max_tokens_from_upstream_error(prompt_overflow_exc, 8192) is None

    # max_completion_tokens is owned by the proxy and must not leak via build_passthrough_extra
    extra = build_passthrough_extra({"max_completion_tokens": 32768, "top_p": 0.9})
    assert "max_completion_tokens" not in extra
    clear_backend_context_limits()


def test_waitress_wsgi_sse_headers_and_anthropic_stream():
    from wsgiref.util import is_hop_by_hop
    from wsgiref.validate import validator
    from flask import Flask, request
    from shared.backends.streaming import (
        SSE_HEADERS,
        flask_sse_from_completion,
        flask_sse_from_upstream,
        tag_anthropic_completion,
        tag_anthropic_upstream,
    )
    from shared.backends.anthropic_flask import messages_response

    # PEP 3333 / Waitress: no hop-by-hop headers (like Connection: keep-alive) in SSE_HEADERS
    for hdr in SSE_HEADERS:
        assert not is_hop_by_hop(hdr), f"Hop-by-hop header forbidden by WSGI/Waitress: {hdr}"

    class _FakeUpstream:
        def __init__(self):
            self.chunks = [
                b'data: {"choices":[{"delta":{"content":"Hello"},"finish_reason":null}]}\n\n',
                b'data: {"choices":[{"delta":{"content":" world"},"finish_reason":"stop"}]}\n\n',
                b"data: [DONE]\n\n",
            ]
            self.closed = False

        def iter_content(self, chunk_size=1024):
            if self.closed:
                raise ValueError("I/O operation on closed file.")
            yield from self.chunks

        def close(self):
            self.closed = True

    app = Flask(__name__)

    @app.route("/v1/chat/completions", methods=["POST"])
    def chat_ep():
        up = _FakeUpstream()
        return tag_anthropic_upstream(flask_sse_from_upstream(up), up)

    def _unwrap_chat(openai_body):
        with app.test_request_context(
            "/v1/chat/completions", method="POST", json=openai_body
        ):
            return chat_ep()

    @app.route("/v1/messages", methods=["POST"])
    def messages_ep():
        return messages_response(request, _unwrap_chat, default_model="qwen/qwen2.5-coder-32b-instruct")

    # Wrap with wsgiref.validate.validator which enforces PEP 3333 hop-by-hop rules like Waitress
    app.wsgi_app = validator(app.wsgi_app)  # type: ignore[method-assign]

    with app.test_client() as client:
        r1 = client.post(
            "/v1/chat/completions",
            json={"model": "qwen/qwen2.5-coder-32b-instruct", "messages": [{"role": "user", "content": "hi"}], "stream": True},
        )
        assert r1.status_code == 200
        assert b"Hello" in r1.data and b"data: [DONE]" in r1.data
        r1.close()

        # Also test /v1/messages with stream=True and prior thinking block (triggers _has_reasoning)
        r2 = client.post(
            "/v1/messages",
            json={
                "model": "qwen/qwen2.5-coder-32b-instruct",
                "stream": True,
                "messages": [
                    {"role": "user", "content": "hi"},
                    {
                        "role": "assistant",
                        "content": [
                            {"type": "thinking", "thinking": "prior thought"},
                            {"type": "text", "text": "hello"},
                        ],
                    },
                    {"role": "user", "content": "follow up"},
                ],
            },
        )
        assert r2.status_code == 200
        text = r2.data.decode("utf-8")
        assert "event: message_start" in text
        assert "Hello" in text and " world" in text
        assert "event: message_stop" in text
        r2.close()

        # Also verify synthesized completion SSE passes WSGI validator
        comp = {
            "id": "chatcmpl-1",
            "choices": [{"message": {"role": "assistant", "content": "synth"}, "finish_reason": "stop"}],
        }
        resp_synth = tag_anthropic_completion(flask_sse_from_completion(comp, model="test"), comp)
        for hdr, _ in resp_synth.headers:
            assert not is_hop_by_hop(hdr), f"Hop-by-hop header in synthesized SSE: {hdr}"


def test_prompt_tool_fallback_and_stream_conversion():
    from shared.backends.openai_tools import (
        apply_prompt_tool_calls_to_completion,
        clear_backend_tool_unsupported,
        inject_prompt_tools_fallback,
        is_backend_tool_unsupported,
        is_context_length_error,
        parse_prompt_tool_calls_from_text,
        record_backend_tool_unsupported,
    )
    from shared.backends.streaming import iter_upstream_sse

    clear_backend_tool_unsupported()

    pydantic_err = (
        "[{'type': 'value_error', 'loc': ('body',), "
        "'msg': 'Value error, The field skip_special_tokens is unsupported', "
        "'input': {'model': 'qwen/qwen2.5-coder-32b-instruct', 'max_tokens': 256}}]"
    )
    assert not is_context_length_error(pydantic_err)

    run_cmd_tools = [
        {
            "type": "function",
            "function": {
                "name": "run_commands",
                "description": "Run non-interactive shell commands.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "commands": {"type": "array", "items": {"type": "string"}}
                    },
                    "required": ["commands"],
                },
            },
        }
    ]
    history = [
        {"role": "system", "content": "You are Cline."},
        {"role": "user", "content": "check git branch and git pull"},
        {
            "role": "assistant",
            "content": "Checking branch.",
            "tool_calls": [
                {
                    "id": "call_1",
                    "type": "function",
                    "function": {
                        "name": "run_commands",
                        "arguments": '{"commands": ["git branch"]}',
                    },
                }
            ],
        },
        {"role": "tool", "tool_call_id": "call_1", "content": "* main\n"},
    ]
    fb_msgs, fb_extra = inject_prompt_tools_fallback(
        history, {"tools": run_cmd_tools, "tool_choice": "auto", "top_p": 0.9}
    )
    assert fb_extra == {"top_p": 0.9}
    assert "<tools>" in fb_msgs[0]["content"]
    assert "<function_call>" in fb_msgs[0]["content"]
    assert "tool_calls" not in fb_msgs[2]
    assert "<function_call>" in fb_msgs[2]["content"]
    assert fb_msgs[3]["role"] == "user"
    assert "<function_results>" in fb_msgs[3]["content"]

    yaml_reply = (
        "Certainly! I'll execute the `git branch` command to check the current branch "
        "and then proceed with the `git pull` command to update the local repository.\n\n"
        "tool_calls:\n"
        '- run_commands: ["git branch", "git pull"]'
    )
    cleaned, tcs = parse_prompt_tool_calls_from_text(yaml_reply, tools=run_cmd_tools)
    assert "tool_calls:" not in cleaned
    assert "Certainly!" in cleaned
    assert len(tcs) == 1
    assert tcs[0]["function"]["name"] == "run_commands"
    assert json.loads(tcs[0]["function"]["arguments"]) == {
        "commands": ["git branch", "git pull"]
    }

    exec_cmd_tools = [
        {
            "type": "function",
            "function": {
                "name": "execute_command",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "command": {"type": "string"},
                        "requires_approval": {"type": "boolean"},
                    },
                    "required": ["command", "requires_approval"],
                },
            },
        }
    ]
    _, coerced_tcs = parse_prompt_tool_calls_from_text(yaml_reply, tools=exec_cmd_tools)
    assert len(coerced_tcs) == 1
    assert coerced_tcs[0]["function"]["name"] == "execute_command"
    assert json.loads(coerced_tcs[0]["function"]["arguments"]) == {
        "command": "git branch && git pull",
        "requires_approval": False,
    }

    raw_comp = {
        "id": "chat-1",
        "choices": [
            {
                "index": 0,
                "finish_reason": "stop",
                "message": {
                    "role": "assistant",
                    "content": (
                        "Running commands now.\n\n"
                        "<function_call>\n"
                        '{"name": "run_commands", "arguments": {"commands": ["git branch", "git pull"]}}\n'
                        "</function_call>"
                    ),
                },
            }
        ],
    }
    converted_comp = apply_prompt_tool_calls_to_completion(raw_comp, tools=run_cmd_tools)
    assert converted_comp["choices"][0]["finish_reason"] == "tool_calls"
    assert converted_comp["choices"][0]["message"]["content"] == "Running commands now."
    assert converted_comp["choices"][0]["message"]["tool_calls"][0]["function"]["name"] == "run_commands"

    class _FakePromptToolStream:
        def __init__(self):
            self._prompt_tools_schema = run_cmd_tools
            self.chunks = [
                b'data: {"id":"chat-1","created":1,"model":"qwen","choices":[{"index":0,"delta":{"role":"assistant","content":"Checking repo.\\n"},"finish_reason":null}]}\n\n',
                b'data: {"id":"chat-1","created":1,"model":"qwen","choices":[{"index":0,"delta":{"content":"<function_call>\\n{\\"name\\": \\"run_commands\\", "},"finish_reason":null}]}\n\n',
                b'data: {"id":"chat-1","created":1,"model":"qwen","choices":[{"index":0,"delta":{"content":"\\"arguments\\": {\\"commands\\": [\\"git branch\\", \\"git pull\\"]}}\\n</function_call>"},"finish_reason":"stop"}]}\n\n',
                b"data: [DONE]\n\n",
            ]
            self.closed = False

        def iter_content(self, chunk_size=1024):
            yield from self.chunks

        def close(self):
            self.closed = True

    up = _FakePromptToolStream()
    sse_text = b"".join(iter_upstream_sse(up)).decode("utf-8")
    assert "Checking repo." in sse_text
    assert "<function_call>" not in sse_text
    assert '"tool_calls"' in sse_text
    assert '"finish_reason": "tool_calls"' in sse_text

    record_backend_tool_unsupported("http://nim-server:8000/v1/chat/completions/")
    assert is_backend_tool_unsupported("http://nim-server:8000/v1/chat/completions")
    clear_backend_tool_unsupported()


if __name__ == "__main__":
    test_extract_search_query()
    test_parse_ddg_html()
    test_tools_extra_and_nudge()
    test_passthrough_extra_keeps_unknown_fields()
    test_preserve_transcript_and_continuation()
    test_context_length_error_mapping()
    test_sse_tool_calls()
    test_thinking_round_trip_and_caller_stays_off_openai()
    test_truncated_tool_json_keeps_siblings()
    test_stream_recovers_cut_json_without_relabeling()
    test_model_free_nim_and_vllm_tool_parser()
    test_tool_unsupported_error_and_escalation_fallback()
    test_upstream_context_overflow_clamping()
    test_waitress_wsgi_sse_headers_and_anthropic_stream()
    test_prompt_tool_fallback_and_stream_conversion()
    print("all tests passed")
