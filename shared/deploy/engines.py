"""Inference engines shared by HF and NIM apps.

Engines:
  vllm    community vLLM OpenAI server (HF weights)
  sglang  community SGLang OpenAI server (HF weights)
  nim     NVIDIA NIM — catalog image, or model-free vLLM/SGLang NIM for
          weights NVIDIA does not host (HF, S3, local, NGC URI)

NIM model-free images (NGC, 2026):
  nvcr.io/nim/nvidia/vllm-model-free-nim
  nvcr.io/nim/nvidia/sglang-model-free-nim
Point them at a model with NIM_MODEL_PATH (hf://, s3://, ngc://, or a
local directory) and optional NIM_SERVED_MODEL_NAME.
"""
from __future__ import annotations

import os
import re
from typing import Optional

ENGINES = ("nim", "vllm", "sglang")

# Community OpenAI servers. SGLang's published image uses `sglang serve`
# and listens on 30000; we remap the container port to 8000 in compose.
VLLM_IMAGE = "vllm/vllm-openai:latest"
SGLANG_IMAGE = "lmsysorg/sglang:latest-runtime"
SGLANG_CONTAINER_PORT = 30000

# Catalog NIM (weights baked into a model-specific image).
NIM_CATALOG_IMAGE = ""
# Generic NIM images that serve a model supplied at runtime.
NIM_VLLM_MODEL_FREE_IMAGE = "nvcr.io/nim/nvidia/vllm-model-free-nim:latest"
NIM_SGLANG_MODEL_FREE_IMAGE = "nvcr.io/nim/nvidia/sglang-model-free-nim:latest"

_MODEL_FREE_MARKERS = (
    "model-free",
    "modelfree",
    "sglang-model-free",
    "vllm-model-free",
)

# Canonical HuggingFace Hub repo IDs (case-sensitive on HF Hub) for common
# lowercase NIM model IDs when served via Model-Free NIM.
_HF_CANONICAL_REPOS = {
    "qwen/qwen2.5-coder-32b-instruct": "Qwen/Qwen2.5-Coder-32B-Instruct",
    "qwen/qwen2.5-coder-14b-instruct": "Qwen/Qwen2.5-Coder-14B-Instruct",
    "qwen/qwen2.5-coder-7b-instruct": "Qwen/Qwen2.5-Coder-7B-Instruct",
    "qwen/qwen2.5-72b-instruct": "Qwen/Qwen2.5-72B-Instruct",
    "qwen/qwen2.5-32b-instruct": "Qwen/Qwen2.5-32B-Instruct",
    "qwen/qwen2.5-14b-instruct": "Qwen/Qwen2.5-14B-Instruct",
    "qwen/qwen2.5-7b-instruct": "Qwen/Qwen2.5-7B-Instruct",
    "qwen/qwen3-235b-a22b": "Qwen/Qwen3-235B-A22B",
    "qwen/qwen3-32b": "Qwen/Qwen3-32B",
    "qwen/qwen3-14b": "Qwen/Qwen3-14B",
    "qwen/qwen3-8b": "Qwen/Qwen3-8B",
    "qwen/qwen3-coder-480b-a35b-instruct": "Qwen/Qwen3-Coder-480B-A35B-Instruct",
    "qwen/qwen3-coder-30b-a3b-instruct": "Qwen/Qwen3-Coder-30B-A3B-Instruct",
    "qwen/qwq-32b": "Qwen/QwQ-32B",
    "meta/llama-3.1-8b-instruct": "meta-llama/Llama-3.1-8B-Instruct",
    "meta/llama-3.1-70b-instruct": "meta-llama/Llama-3.1-70B-Instruct",
    "meta/llama-3.1-405b-instruct": "meta-llama/Llama-3.1-405B-Instruct",
    "meta/llama-3.3-70b-instruct": "meta-llama/Llama-3.3-70B-Instruct",
    "mistralai/mistral-large-2-instruct": "mistralai/Mistral-Large-Instruct-2407",
    "mistralai/codestral-22b-instruct-v0.1": "mistralai/Codestral-22B-v0.1",
    "mistralai/devstral-small-2505": "mistralai/Devstral-Small-2505",
    "deepseek-ai/deepseek-r1": "deepseek-ai/DeepSeek-R1",
    "deepseek-ai/deepseek-v3": "deepseek-ai/DeepSeek-V3",
    "deepseek-ai/deepseek-coder-v2-instruct": "deepseek-ai/DeepSeek-Coder-V2-Instruct",
    "moonshotai/kimi-k2-instruct": "moonshotai/Kimi-K2-Instruct",
    "moonshotai/kimi-k2-thinking": "moonshotai/Kimi-K2-Thinking",
    "moonshotai/kimi-k3": "moonshotai/Kimi-K3",
    "openai/gpt-oss-120b": "openai/gpt-oss-120b",
    "openai/gpt-oss-20b": "openai/gpt-oss-20b",
}

# Models whose catalog NIM image either does not exist on NGC or disables
# OpenAI tool calling in its baked profile (e.g. qwen/qwen2.5-coder-32b-instruct
# and llama-3.3-nemotron-super-49b return HTTP 400 "Tool use has not been
# enabled"), so self-hosted NIM deployments should use Model-Free NIM.
_MODEL_FREE_PREFERRED_HINTS = (
    "qwen2.5-coder",
    "qwen2.5-14b",
    "qwen2.5-7b",
    "qwen3-32b",
    "qwen3-14b",
    "qwen3-8b",
    "qwen3-coder",
    "qwq",
    "kimi",
    "moonshotai/",
    "devstral",
    "codestral",
    "deepseek-coder",
    "deepseek-r1-distill",
    "nemotron-super",
    "nemotron-nano",
    "gpt-oss",
    "glm-4",
    "glm4",
    "granite",
    "minimax",
    "starcoder2",
)

# Hugging Face Hub organization prefixes that are not NGC NIM catalog teams.
_HF_ONLY_ORG_PREFIXES = (
    "qwen/",  # handled selectively below unless uppercase HF org is given
    "meta-llama/",
    "moonshotai/",
    "nousresearch/",
    "thudm/",
    "zai-org/",
    "ibm-granite/",
    "01-ai/",
    "allenai/",
    "bigcode/",
    "CohereForAI/",
    "cohereforai/",
    "minimaxai/",
    "internlm/",
    "openbmb/",
)


def normalize_engine(engine: Optional[str], default: str = "vllm") -> str:
    value = (engine or default or "vllm").strip().lower()
    if value in ("sg", "sgl"):
        value = "sglang"
    if value not in ENGINES:
        raise ValueError(
            "engine must be nim|vllm|sglang, got %s" % (engine or "")
        )
    return value


def is_model_free_nim_image(image: str) -> bool:
    """True when the NIM image expects NIM_MODEL_PATH instead of baked weights."""
    low = (image or "").strip().lower()
    if not low:
        return False
    return any(marker in low for marker in _MODEL_FREE_MARKERS)


def is_sglang_nim_image(image: str) -> bool:
    """True when a NIM image runs the SGLang backend."""
    low = (image or "").strip().lower()
    return "sglang" in low


def prefers_model_free_nim(model_id: str) -> bool:
    """True when model_id needs Model-Free NIM (e.g. for tool calling or HF weights)."""
    raw = (model_id or "").strip()
    low = raw.lower()
    if not low:
        return False
    if low.startswith(("hf://", "s3://", "/")):
        return True
    if any(hint in low for hint in _MODEL_FREE_PREFERRED_HINTS):
        return True
    # Uppercase HF org/model IDs (e.g. Qwen/..., meta-llama/...) or HF-only orgs
    if raw.startswith("Qwen/"):
        return True
    if any(low.startswith(prefix) for prefix in _HF_ONLY_ORG_PREFIXES if prefix != "qwen/"):
        return True
    return False


def nim_model_path(model_id: str, explicit: str = "") -> str:
    """Build NIM_MODEL_PATH. Explicit wins; HF ids get an hf:// prefix."""
    raw = (explicit or "").strip()
    if raw:
        return raw
    model = (model_id or "").strip()
    if not model:
        return ""
    if "://" in model or model.startswith("/"):
        return model
    canonical = _HF_CANONICAL_REPOS.get(model.lower(), model)
    return "hf://%s" % canonical


def served_model_name(model_id: str, explicit: str = "") -> str:
    """Name clients send as OpenAI `model`. NIM derives one if left empty."""
    name = (explicit or model_id or "").strip()
    if name.startswith("hf://"):
        name = name[len("hf://") :]
    return name


def default_tool_call_parser(
    engine: str,
    model_id: str = "",
    image: str = "",
) -> str:
    """
    Default `--tool-call-parser` for tool-capable models when not explicitly set.

    Catalog NIM images manage their own configuration and return "".
    Model-Free NIM, vLLM, and SGLang require a backend-specific parser name:
      - SGLang: qwen25, llama3, mistral, deepseekv3, kimi_k2, glm4, gpt-oss,
                pythonic, minimax, internlm
      - vLLM:   hermes, qwen3_coder, llama3_json, mistral, deepseek_v3,
                kimi_k2, glm4, openai, granite, minimax, internlm, jamba
    """
    engine = normalize_engine(engine)
    if engine == "nim" and not is_model_free_nim_image(image):
        return ""

    use_sglang = engine == "sglang" or (
        engine == "nim" and is_sglang_nim_image(image)
    )
    mid = (model_id or "").strip().lower()
    if not mid:
        return ""

    if "qwen3-coder" in mid or "qwen3_coder" in mid:
        return "qwen25" if use_sglang else "qwen3_coder"
    if any(k in mid for k in ("qwen2.5", "qwen3", "qwq", "hermes", "nous-hermes")):
        return "qwen25" if use_sglang else "hermes"
    if any(k in mid for k in ("llama-3", "llama3", "llama-4", "llama4", "nemotron")):
        return "llama3" if use_sglang else "llama3_json"
    if any(k in mid for k in ("mistral", "mixtral", "codestral", "devstral", "pixtral")):
        return "mistral"
    if any(k in mid for k in ("deepseek-v3", "deepseek-r1", "deepseek-coder")):
        return "deepseekv3" if use_sglang else "deepseek_v3"
    if any(k in mid for k in ("kimi-k2", "kimi-k3", "moonshot")):
        return "kimi_k2"
    if any(k in mid for k in ("glm-4", "glm4", "chatglm")):
        return "glm4"
    if "gpt-oss" in mid or "gpt_oss" in mid:
        return "gpt-oss" if use_sglang else "openai"
    if "granite" in mid:
        return "pythonic" if use_sglang else "granite"
    if "minimax" in mid:
        return "minimax"
    if "internlm" in mid:
        return "internlm"
    if "jamba" in mid and not use_sglang:
        return "jamba"
    return ""


def default_reasoning_parser(
    engine: str,
    model_id: str = "",
    image: str = "",
) -> str:
    """
    Default `--reasoning-parser` for thinking/reasoning models when not explicitly set.

    Separates `<think>...</think>` blocks into `reasoning_content` so they do
    not collide with structured tool calls.
    """
    engine = normalize_engine(engine)
    if engine == "nim" and not is_model_free_nim_image(image):
        return ""

    use_sglang = engine == "sglang" or (
        engine == "nim" and is_sglang_nim_image(image)
    )
    mid = (model_id or "").strip().lower()
    if not mid:
        return ""

    if "deepseek-r1" in mid or "qwq" in mid:
        return "deepseek-r1" if use_sglang else "deepseek_r1"
    if "qwen3" in mid and "coder" not in mid:
        return "qwen3"
    if "kimi-k2-thinking" in mid or "kimi-k3" in mid:
        return "kimi" if use_sglang else "deepseek_r1"
    if "glm-4.5" in mid or "glm4.5" in mid:
        return "glm45"
    return ""


def default_image(engine: str, model_id: str = "") -> str:
    engine = normalize_engine(engine)
    if engine == "sglang":
        return os.getenv("SGLANG_IMAGE", SGLANG_IMAGE).strip() or SGLANG_IMAGE
    if engine == "vllm":
        return os.getenv("VLLM_IMAGE", VLLM_IMAGE).strip() or VLLM_IMAGE
    # NIM: catalog image unless the operator asked for a model-free backend
    # or the model requires Model-Free NIM for tool calling.
    explicit = os.getenv("NIM_IMAGE", "").strip()
    if explicit:
        return explicit
    backend = os.getenv("NIM_BACKEND", os.getenv("NIM_ENGINE", "")).strip().lower()
    if backend in ("sglang", "sg", "sgl"):
        return NIM_SGLANG_MODEL_FREE_IMAGE
    if backend in ("vllm", "model-free", "modelfree", "model_free"):
        return NIM_VLLM_MODEL_FREE_IMAGE
    mid = (model_id or default_model_id("nim")).strip()
    if mid and prefers_model_free_nim(mid):
        return NIM_SGLANG_MODEL_FREE_IMAGE
    if mid:
        return f"nvcr.io/nim/{mid.lower()}:latest"
    return NIM_CATALOG_IMAGE


def default_model_id(engine: str) -> str:
    engine = normalize_engine(engine)
    if engine == "nim":
        return os.getenv("NIM_MODEL_NAME", "").strip()
    return os.getenv(
        "SGLANG_MODEL" if engine == "sglang" else "VLLM_MODEL",
        os.getenv("HF_MODEL_NAME", ""),
    ).strip()


def default_port(engine: str, fallback: int = 8000) -> int:
    engine = normalize_engine(engine)
    if engine == "nim":
        name = "NIM_PORT"
    elif engine == "sglang":
        name = "SGLANG_PORT"
    else:
        name = "VLLM_PORT"
    raw = os.getenv(name, "")
    if raw.strip() == "":
        return fallback
    try:
        return int(raw)
    except ValueError:
        return fallback


def container_port(engine: str, image: str = "") -> int:
    """Port the process listens on *inside* the container."""
    engine = normalize_engine(engine)
    if engine == "sglang" and not is_model_free_nim_image(image):
        raw = os.getenv("SGLANG_CONTAINER_PORT", "")
        if raw.strip():
            try:
                return int(raw)
            except ValueError:
                pass
        return SGLANG_CONTAINER_PORT
    return 8000


def service_prefix(engine: str) -> str:
    return normalize_engine(engine)


def yaml_quote(value: str) -> str:
    return '"' + str(value).replace("\\", "\\\\").replace('"', '\\"') + '"'


def slug(value: str) -> str:
    text = re.sub(r"[^a-zA-Z0-9_.-]+", "-", (value or "app").strip().lower())
    return text.strip("-") or "app"
