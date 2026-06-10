"""
LLM Factory - Unified interface for multiple LLM providers.
Supports:
  - Local Ollama models
  - OpenAI-compatible API providers (DeepSeek, Kimi, MiniMax, Qwen, Zhipu, etc.)
"""
import os
import logging
from typing import Optional
from dotenv import load_dotenv
from langchain_ollama import ChatOllama
from langchain_openai import ChatOpenAI
from langchain_core.language_models.chat_models import BaseChatModel

load_dotenv()
logger = logging.getLogger(__name__)

# Provider configuration: mapping provider name -> env key prefix
PROVIDER_CONFIG = {
    "deepseek": {
        "env_key": "DEEPSEEK_API_KEY",
        "env_base": "DEEPSEEK_BASE_URL",
        "default_base": "https://api.deepseek.com",
        "models": ["deepseek-chat", "deepseek-reasoner"],
    },
    "kimi": {
        "env_key": "MOONSHOT_API_KEY",
        "env_base": "MOONSHOT_BASE_URL",
        "default_base": "https://api.moonshot.cn/v1",
        "models": ["moonshot-v1-8k", "moonshot-v1-32k", "moonshot-v1-128k"],
    },
    "minimax": {
        "env_key": "MINIMAX_API_KEY",
        "env_base": "MINIMAX_BASE_URL",
        "default_base": "https://api.minimax.chat/v1",
        "models": ["minimax-abab5.5", "minimax-abab6.5"],
    },
    "qwen": {
        "env_key": "QWEN_API_KEY",
        "env_base": "QWEN_BASE_URL",
        "default_base": "https://dashscope.aliyuncs.com/compatible-mode/v1",
        "models": ["qwen-plus", "qwen-max", "qwen-turbo"],
    },
    "zhipu": {
        "env_key": "ZHIPU_API_KEY",
        "env_base": "ZHIPU_BASE_URL",
        "default_base": "https://open.bigmodel.cn/api/paas/v4",
        "models": ["glm-4-plus", "glm-4-air", "glm-4-flash"],
    },
}


def get_ollama_models() -> list:
    """Fetch available models from local Ollama instance."""
    try:
        import requests
        ollama_host = os.getenv("OLLAMA_HOST", "http://localhost:11434")
        resp = requests.get(f"{ollama_host}/api/tags", timeout=5)
        if resp.status_code == 200:
            models = resp.json().get("models", [])
            return [m["name"] for m in models]
    except Exception as e:
        logger.warning(f"Failed to fetch Ollama models: {e}")
    return []


def get_available_api_providers() -> list[dict]:
    """Detect which API providers have keys configured."""
    providers = []
    for name, cfg in PROVIDER_CONFIG.items():
        key = os.getenv(cfg["env_key"])
        if key:
            providers.append({
                "provider": name.capitalize(),
                "models": cfg["models"],
                "configured": True,
            })
    return providers


def create_llm(
    model_type: str = "ollama",
    model_name: Optional[str] = None,
    temperature: float = 0.7,
    streaming: bool = True,
) -> BaseChatModel:
    """
    Create a chat model instance.

    Args:
        model_type: "ollama" or "api"
        model_name: specific model name (e.g., "llama3", "deepseek-chat")
        temperature: LLM temperature
        streaming: enable streaming output

    Returns:
        BaseChatModel instance
    """
    if model_type == "ollama":
        model = model_name or os.getenv("OLLAMA_MODEL", "llama3")
        ollama_host = os.getenv("OLLAMA_HOST", "http://localhost:11434")
        logger.info(f"Creating Ollama LLM: model={model}, host={ollama_host}")
        return ChatOllama(
            model=model,
            base_url=ollama_host,
            temperature=temperature,
            streaming=streaming,
        )

    elif model_type == "api":
        # Auto-detect provider from model name
        provider = _detect_provider(model_name or "")
        if not provider:
            raise ValueError(f"Unknown model: {model_name}. Cannot determine API provider.")

        cfg = PROVIDER_CONFIG[provider]
        api_key = os.getenv(cfg["env_key"])
        base_url = os.getenv(cfg["env_base"], cfg["default_base"])

        if not api_key:
            raise ValueError(f"API key for {provider} not configured. Set {cfg['env_key']} in .env")

        logger.info(f"Creating API LLM: provider={provider}, model={model_name}, base_url={base_url}")
        return ChatOpenAI(
            model=model_name or cfg["models"][0],
            api_key=api_key,
            base_url=base_url,
            temperature=temperature,
            streaming=streaming,
        )

    else:
        raise ValueError(f"Unsupported model_type: {model_type}. Use 'ollama' or 'api'.")


def _detect_provider(model_name: str) -> Optional[str]:
    """Detect which provider a model name belongs to."""
    for provider, cfg in PROVIDER_CONFIG.items():
        if any(m in model_name for m in cfg["models"]):
            return provider
    # Heuristic fallback
    for provider, cfg in PROVIDER_CONFIG.items():
        if provider in model_name.lower():
            return provider
    return None