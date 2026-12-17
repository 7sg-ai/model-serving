"""
Prompt-based tool-calling fallback for OpenAI-compatible backends.
"""
from __future__ import annotations

import hashlib
import json
import re
from typing import Any, Dict, List, Optional, Sequence, Tuple

PROMPT_TOOL_HEADER = "# Tool Calling Format"

_FUNCTION_CALL_TAG_RE = re.compile(
    r"<(function_call|tool_call)>\s*(.*?)\s*</\1>",
    re.DOTALL | re.IGNORECASE,
)
_UNCLOSED_FUNCTION_CALL_RE = re.compile(
    r"<(function_call|tool_call)>\s*(\{[\s\S]*)$",
    re.IGNORECASE,
)
_LLAMA_FUNCTION_TAG_RE = re.compile(
    r"<function=([a-zA-Z0-9_.-]+)>\s*(\{.*?\})\s*</function>",
    re.DOTALL | re.IGNORECASE,
)
_FENCED_BLOCK_RE = re.compile(
    r"```(?:json|tool_call|function_call)?\s*(\{[\s\S]*?\})\s*```",
    re.IGNORECASE,
)
_YAML_TOOL_CALLS_BLOCK_RE = re.compile(
    r"(?:^|\n)[ \t]*(?:\*\*|#+[ \t]*)?tool_calls(?:\*\*)?:[ \t]*\n((?:[ \t]*-[ \t]+[^\n]+(?:\n|$))+)",
    re.IGNORECASE,
)
_YAML_TOOL_ITEM_RE = re.compile(
    r"^[ \t]*-[ \t]+([a-zA-Z_][a-zA-Z0-9_.-]*)[ \t]*:[ \t]*(.+)$"
)
_LABEL_FENCED_CMD_RE = re.compile(
    r"(?:^|\n)[ \t]*(?:\*\*)?([a-zA-Z_][a-zA-Z0-9_.-]*)(?:\*\*)?:[ \t]*\n```(?:bash|sh|shell|zsh)?\s*\n([\s\S]*?)```",
    re.IGNORECASE,
)

_TOOL_SYNONYM_GROUPS: Tuple[Tuple[str, ...], ...] = (
    ("run_commands", "execute_command", "run_command", "bash", "shell", "terminal", "exec_command"),
    ("read_files", "read_file", "view_file", "cat_file"),
    ("search_codebase", "search_files", "grep", "ripgrep", "search"),
    ("editor", "write_to_file", "replace_in_file", "edit_file", "apply_diff"),
    ("ask_question", "ask_followup_question"),
)


def normalize_tool_specs(tools: Any) -> Dict[str, Dict[str, Any]]:
    """Map tool name -> OpenAI function schema dict."""
    spec_map: Dict[str, Dict[str, Any]] = {}
    for item in tools or []:
        if not isinstance(item, dict):
            continue
        fn = item.get("function") if isinstance(item.get("function"), dict) else item
        if not isinstance(fn, dict):
            continue
        name = str(fn.get("name") or "").strip()
        if name:
            spec_map[name] = fn
    return spec_map


def resolve_tool_name(raw_name: str, spec_map: Dict[str, Dict[str, Any]]) -> Optional[str]:
    """Resolve `raw_name` against declared tools (exact, case-insensitive, or synonym)."""
    candidate = (raw_name or "").strip()
    if not candidate:
        return None
    if not spec_map:
        return candidate
    if candidate in spec_map:
        return candidate
    low = candidate.lower()
    for name in spec_map:
        if name.lower() == low:
            return name
    for group in _TOOL_SYNONYM_GROUPS:
        if low in group:
            for member in group:
                for name in spec_map:
                    if name.lower() == member:
                        return name
    return None


def coerce_tool_arguments(
    raw_args: Any,
    fn_spec: Optional[Dict[str, Any]],
) -> Dict[str, Any]:
    """Coerce parsed tool arguments to match the target function's JSON schema."""
    if isinstance(raw_args, str):
        s = raw_args.strip()
        if s:
            try:
                raw_args = json.loads(s)
            except json.JSONDecodeError:
                pass

    params = (fn_spec or {}).get("parameters")
    props = (
        params.get("properties")
        if isinstance(params, dict) and isinstance(params.get("properties"), dict)
        else {}
    )
    required = (
        list(params.get("required"))
        if isinstance(params, dict) and isinstance(params.get("required"), list)
        else []
    )

    if isinstance(raw_args, dict):
        args: Dict[str, Any] = dict(raw_args)
    elif isinstance(raw_args, list):
        if "commands" in props:
            args = {"commands": [str(x) for x in raw_args]}
        elif "command" in props:
            args = {"command": " && ".join(str(x) for x in raw_args if str(x).strip())}
        elif "files" in props:
            args = {
                "files": [
                    x if isinstance(x, dict) else {"path": str(x)}
                    for x in raw_args
                ]
            }
        elif "queries" in props:
            args = {"queries": [str(x) for x in raw_args]}
        elif len(required) == 1:
            args = {required[0]: raw_args}
        elif len(props) == 1:
            args = {next(iter(props)): raw_args}
        else:
            args = {"items": raw_args}
    elif raw_args is None:
        args = {}
    else:
        scalar = str(raw_args).strip()
        if "command" in props:
            args = {"command": scalar}
        elif "commands" in props:
            args = {"commands": [scalar] if scalar else []}
        elif "path" in props:
            args = {"path": scalar}
        elif len(required) == 1:
            req_key = required[0]
            req_prop = props.get(req_key) if isinstance(props.get(req_key), dict) else {}
            if req_prop.get("type") == "array":
                args = {req_key: [scalar] if scalar else []}
            else:
                args = {req_key: scalar}
        else:
            args = {"value": scalar}

    if "commands" in props and "commands" not in args and "command" in args:
        cmd_val = args.pop("command")
        if isinstance(cmd_val, list):
            args["commands"] = [str(x) for x in cmd_val]
        elif isinstance(cmd_val, str) and cmd_val.strip():
            args["commands"] = [cmd_val.strip()]
    elif "command" in props and "command" not in args and "commands" in args:
        cmds_val = args.pop("commands")
        if isinstance(cmds_val, list):
            args["command"] = " && ".join(str(x).strip() for x in cmds_val if str(x).strip())
        elif isinstance(cmds_val, str):
            args["command"] = cmds_val

    for req_key in required:
        if req_key not in args:
            prop_schema = props.get(req_key) if isinstance(props.get(req_key), dict) else {}
            if prop_schema.get("type") == "boolean":
                args[req_key] = bool(prop_schema.get("default", False))

    return args


def build_prompt_tools_instructions(
    tools: Any,
    tool_choice: Any = None,
) -> str:
    """Build system-prompt instructions for prompt-based `<function_call>` emulation."""
    if not isinstance(tools, list) or not tools or tool_choice == "none":
        return ""
    serialized_tools: List[str] = []
    for t in tools:
        if not isinstance(t, dict):
            continue
        if "function" in t and isinstance(t["function"], dict):
            entry = {"type": "function", "function": t["function"]}
        else:
            entry = {"type": "function", "function": t}
        try:
            serialized_tools.append(json.dumps(entry, ensure_ascii=False))
        except (TypeError, ValueError):
            continue
    if not serialized_tools:
        return ""

    choice_line = ""
    if tool_choice == "required":
        choice_line = "\nYou MUST call at least one tool in this response using <function_call>...</function_call>."
    elif isinstance(tool_choice, dict):
        fn_name = (tool_choice.get("function") or {}).get("name") or tool_choice.get("name")
        if fn_name:
            choice_line = (
                f'\nYou MUST call the "{fn_name}" tool in this response using <function_call>...</function_call>.'
            )

    return (
        f"\n\n{PROMPT_TOOL_HEADER}\n"
        "You have access to the following tools:\n"
        "<tools>\n"
        + "\n".join(serialized_tools)
        + "\n</tools>\n\n"
        'To invoke a tool, you MUST output a JSON object with "name" and "arguments" '
        "wrapped in <function_call></function_call> XML tags:\n"
        "<function_call>\n"
        '{"name": "<tool_name>", "arguments": {<args-json-object>}}\n'
        "</function_call>\n"
        "Do NOT write `tool_calls:` YAML or markdown lists. Always emit <function_call>...</function_call> "
        "with valid JSON arguments matching the tool's parameters schema."
        f"{choice_line}"
    )


def inject_prompt_tools_fallback(
    messages: Sequence[Dict[str, Any]],
    extra: Optional[Dict[str, Any]],
) -> Tuple[List[Dict[str, Any]], Optional[Dict[str, Any]]]:
    """
    Convert OpenAI `tools` + tool-protocol messages into prompt-based `<function_call>`
    instructions so backends without native tool calling still execute IDE tools.
    """
    from .openai_tools import strip_tools_from_extra

    tools = (extra or {}).get("tools")
    tool_choice = (extra or {}).get("tool_choice")
    cleaned_extra = strip_tools_from_extra(extra)

    call_id_to_name: Dict[str, str] = {}
    for m in messages or []:
        if not isinstance(m, dict):
            continue
        for tc in m.get("tool_calls") or []:
            if isinstance(tc, dict) and tc.get("id"):
                fn_name = str((tc.get("function") or {}).get("name") or "")
                if fn_name:
                    call_id_to_name[str(tc["id"])] = fn_name

    converted: List[Dict[str, Any]] = []
    pending_tool_results: List[str] = []

    def _flush_tool_results() -> None:
        if not pending_tool_results:
            return
        block = "<function_results>\n" + "\n".join(pending_tool_results) + "\n</function_results>"
        converted.append({"role": "user", "content": block})
        pending_tool_results.clear()

    for m in messages or []:
        if not isinstance(m, dict):
            continue
        role = m.get("role") or "user"
        if role == "tool":
            tc_id = str(m.get("tool_call_id") or "")
            fn_name = str(m.get("name") or call_id_to_name.get(tc_id) or "tool")
            content = m.get("content")
            if not isinstance(content, str):
                try:
                    content = json.dumps(content, ensure_ascii=False)
                except (TypeError, ValueError):
                    content = str(content or "")
            pending_tool_results.append(
                f'<result call_id="{tc_id}" name="{fn_name}">\n{content}\n</result>'
            )
            continue

        _flush_tool_results()

        if role == "assistant" and (m.get("tool_calls") or m.get("function_call")):
            prose = m.get("content") if isinstance(m.get("content"), str) else ""
            call_blocks: List[str] = []
            for tc in m.get("tool_calls") or []:
                if not isinstance(tc, dict):
                    continue
                fn = tc.get("function") or {}
                name = fn.get("name") or ""
                raw_args = fn.get("arguments")
                if isinstance(raw_args, str):
                    try:
                        args_obj = json.loads(raw_args)
                    except json.JSONDecodeError:
                        args_obj = raw_args
                else:
                    args_obj = raw_args if raw_args is not None else {}
                call_json = json.dumps(
                    {"name": name, "arguments": args_obj}, ensure_ascii=False
                )
                call_blocks.append(f"<function_call>\n{call_json}\n</function_call>")
            if not call_blocks and isinstance(m.get("function_call"), dict):
                fc = m["function_call"]
                name = fc.get("name") or ""
                raw_args = fc.get("arguments")
                try:
                    args_obj = json.loads(raw_args) if isinstance(raw_args, str) else (raw_args or {})
                except json.JSONDecodeError:
                    args_obj = raw_args
                call_json = json.dumps(
                    {"name": name, "arguments": args_obj}, ensure_ascii=False
                )
                call_blocks.append(f"<function_call>\n{call_json}\n</function_call>")
            combined_content = "\n\n".join(
                part for part in ([prose.strip()] if prose and prose.strip() else []) + call_blocks
            )
            new_msg = {
                k: v
                for k, v in m.items()
                if k not in ("tool_calls", "function_call")
            }
            new_msg["content"] = combined_content or ""
            converted.append(new_msg)
            continue

        converted.append(dict(m))

    _flush_tool_results()

    instructions = build_prompt_tools_instructions(tools, tool_choice)
    if instructions:
        injected = False
        for i, m in enumerate(converted):
            if m.get("role") == "system" and isinstance(m.get("content"), str):
                if PROMPT_TOOL_HEADER not in m["content"] and "<function_call>" not in m["content"]:
                    updated = dict(m)
                    updated["content"] = m["content"].rstrip() + instructions
                    converted[i] = updated
                injected = True
                break
        if not injected:
            converted.insert(0, {"role": "system", "content": instructions.lstrip()})

    return converted, cleaned_extra


def _try_parse_json_dict(raw: str) -> Optional[Dict[str, Any]]:
    """Parse a JSON object, repairing trailing cutoffs if needed."""
    text = (raw or "").strip()
    if not text:
        return None
    try:
        parsed = json.loads(text)
        if isinstance(parsed, dict):
            return parsed
    except json.JSONDecodeError:
        pass
    try:
        from .anthropic_response import repair_tool_input

        repaired = repair_tool_input(text)
        if isinstance(repaired, dict):
            return repaired
    except Exception:
        pass
    return None


def parse_prompt_tool_calls_from_text(
    text: str,
    tools: Any = None,
) -> Tuple[str, List[Dict[str, Any]]]:
    """
    Extract tool calls from assistant text and return `(cleaned_text, openai_tool_calls)`.
    """
    if not isinstance(text, str) or not text.strip():
        return text or "", []

    spec_map = normalize_tool_specs(tools)
    extracted: List[Tuple[str, Dict[str, Any]]] = []
    spans_to_remove: List[Tuple[int, int]] = []

    def _add_candidate(raw_name: str, raw_args: Any, span: Tuple[int, int]) -> bool:
        resolved = resolve_tool_name(raw_name, spec_map)
        if not resolved:
            return False
        coerced = coerce_tool_arguments(raw_args, spec_map.get(resolved))
        extracted.append((resolved, coerced))
        spans_to_remove.append(span)
        return True

    def _overlaps(span: Tuple[int, int]) -> bool:
        s, e = span
        return any(not (e <= os or s >= oe) for os, oe in spans_to_remove)

    for m in _FUNCTION_CALL_TAG_RE.finditer(text):
        body = m.group(2).strip()
        obj = _try_parse_json_dict(body)
        if isinstance(obj, dict) and obj.get("name"):
            _add_candidate(
                str(obj["name"]),
                obj.get("arguments", obj.get("parameters", {})),
                m.span(),
            )

    if not extracted:
        m_unclosed = _UNCLOSED_FUNCTION_CALL_RE.search(text)
        if m_unclosed and not _overlaps(m_unclosed.span()):
            obj = _try_parse_json_dict(m_unclosed.group(2))
            if isinstance(obj, dict) and obj.get("name"):
                _add_candidate(
                    str(obj["name"]),
                    obj.get("arguments", obj.get("parameters", {})),
                    m_unclosed.span(),
                )

    for m in _LLAMA_FUNCTION_TAG_RE.finditer(text):
        if _overlaps(m.span()):
            continue
        fn_name = m.group(1).strip()
        obj = _try_parse_json_dict(m.group(2))
        if obj is not None:
            _add_candidate(fn_name, obj, m.span())

    for m in _FENCED_BLOCK_RE.finditer(text):
        if _overlaps(m.span()):
            continue
        obj = _try_parse_json_dict(m.group(1))
        if isinstance(obj, dict) and obj.get("name") and ("arguments" in obj or "parameters" in obj):
            _add_candidate(
                str(obj["name"]),
                obj.get("arguments", obj.get("parameters", {})),
                m.span(),
            )

    for m in _YAML_TOOL_CALLS_BLOCK_RE.finditer(text):
        if _overlaps(m.span()):
            continue
        block_lines = m.group(1).splitlines()
        matched_any = False
        for line in block_lines:
            item_m = _YAML_TOOL_ITEM_RE.match(line)
            if not item_m:
                continue
            key_name = item_m.group(1).strip()
            val_str = item_m.group(2).strip()
            parsed_val: Any = val_str
            if val_str.startswith(("[", "{", '"')):
                try:
                    parsed_val = json.loads(val_str)
                except json.JSONDecodeError:
                    parsed_val = val_str
            resolved = resolve_tool_name(key_name, spec_map)
            if resolved:
                coerced = coerce_tool_arguments(parsed_val, spec_map.get(resolved))
                extracted.append((resolved, coerced))
                matched_any = True
        if matched_any:
            spans_to_remove.append(m.span())

    if not extracted and '"name"' in text and ('"arguments"' in text or '"parameters"' in text):
        decoder = json.JSONDecoder()
        idx = 0
        while idx < len(text):
            brace = text.find("{", idx)
            if brace < 0:
                break
            try:
                obj, end_idx = decoder.raw_decode(text, brace)
            except json.JSONDecodeError:
                idx = brace + 1
                continue
            if (
                isinstance(obj, dict)
                and obj.get("name")
                and ("arguments" in obj or "parameters" in obj)
            ):
                span = (brace, end_idx)
                if not _overlaps(span):
                    if _add_candidate(
                        str(obj["name"]),
                        obj.get("arguments", obj.get("parameters", {})),
                        span,
                    ):
                        idx = end_idx
                        continue
            idx = brace + 1

    if not extracted and spec_map:
        for m in _LABEL_FENCED_CMD_RE.finditer(text):
            if _overlaps(m.span()):
                continue
            label = m.group(1).strip()
            resolved = resolve_tool_name(label, spec_map)
            if not resolved:
                continue
            cmd_lines = [
                ln.strip()
                for ln in m.group(2).splitlines()
                if ln.strip() and not ln.strip().startswith("#")
            ]
            if cmd_lines:
                coerced = coerce_tool_arguments(cmd_lines, spec_map.get(resolved))
                extracted.append((resolved, coerced))
                spans_to_remove.append(m.span())

    if not extracted:
        return text, []

    cleaned = text
    for start, end in sorted(spans_to_remove, key=lambda x: x[0], reverse=True):
        cleaned = cleaned[:start] + cleaned[end:]
    cleaned = cleaned.strip()

    tool_calls: List[Dict[str, Any]] = []
    for i, (name, args_dict) in enumerate(extracted):
        digest = hashlib.sha256(
            f"{name}:{i}:{json.dumps(args_dict, sort_keys=True)}".encode("utf-8")
        ).hexdigest()[:16]
        tool_calls.append(
            {
                "id": f"call_{digest}",
                "type": "function",
                "function": {
                    "name": name,
                    "arguments": json.dumps(args_dict, ensure_ascii=False),
                },
            }
        )
    return cleaned, tool_calls


def apply_prompt_tool_calls_to_completion(
    result: Dict[str, Any],
    tools: Any = None,
) -> Dict[str, Any]:
    """
    If `result` has no structured `tool_calls` but `message.content` contains
    prompt-style tool calls (`<function_call>`, `<tool_call>`, `tool_calls:`, etc.),
    convert them into standard OpenAI `message.tool_calls` and set
    `finish_reason = "tool_calls"`.
    """
    if not isinstance(result, dict):
        return result
    choices = result.get("choices")
    if not isinstance(choices, list) or not choices:
        return result
    choice0 = choices[0]
    if not isinstance(choice0, dict):
        return result
    msg = choice0.get("message")
    if not isinstance(msg, dict):
        return result
    if msg.get("tool_calls"):
        return result
    content = msg.get("content")
    if not isinstance(content, str) or not content.strip():
        return result

    cleaned_text, tool_calls = parse_prompt_tool_calls_from_text(content, tools=tools)
    if not tool_calls:
        return result

    new_msg = dict(msg)
    new_msg["content"] = cleaned_text if cleaned_text else None
    new_msg["tool_calls"] = tool_calls

    new_choice = dict(choice0)
    new_choice["message"] = new_msg
    new_choice["finish_reason"] = "tool_calls"

    new_result = dict(result)
    new_result["choices"] = [new_choice] + list(choices[1:])
    return new_result





