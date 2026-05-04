"""Load agent system prompts from Langfuse Prompt Management (label production)."""

from __future__ import annotations

# Prompt names must match Langfuse UI (Prompts).
PROMPT_SUPERVISOR = "supervisor"
PROMPT_PLANNER = "planner"
PROMPT_RESEARCHER = "researcher"
PROMPT_CRITIC = "critic"
PROMPT_MARKET_ANALYST = "market_analyst"
PROMPT_MARKET_CRITIC = "market_critic"
PROMPT_MARKET_COMPILER = "market_compiler"

_TEST_OVERRIDES: dict[str, str] | None = None


def install_test_prompt_overrides(prompts: dict[str, str]) -> None:
    global _TEST_OVERRIDES
    _TEST_OVERRIDES = dict(prompts)


def clear_test_prompt_overrides() -> None:
    global _TEST_OVERRIDES
    _TEST_OVERRIDES = None


def langfuse_client_for_prompts():
    """Return a Langfuse client (explicit credentials when set in Settings / .env)."""
    from config import Settings
    from langfuse import Langfuse, get_client
    from langfuse_env import langfuse_configured

    s = Settings()
    if not langfuse_configured(s):
        return get_client()
    assert s.langfuse_public_key and s.langfuse_secret_key and s.langfuse_base_url
    return Langfuse(
        public_key=s.langfuse_public_key.get_secret_value(),
        secret_key=s.langfuse_secret_key.get_secret_value(),
        host=s.langfuse_base_url,
    )


def get_system_prompt(name: str, *, label: str = "production") -> str:
    if _TEST_OVERRIDES is not None:
        if name not in _TEST_OVERRIDES:
            raise KeyError(f"Missing test prompt override for {name!r}")
        return _TEST_OVERRIDES[name]

    client = langfuse_client_for_prompts()
    try:
        prompt = client.get_prompt(name, label=label, type="text")
    except Exception as e:
        err = str(e).lower()
        if "not found" in err or "404" in err:
            raise RuntimeError(
                f"Langfuse has no text prompt {name!r} with label {label!r}. "
                "In Langfuse: Prompts → New prompt → name exactly "
                f"'{name}' → paste system prompt → add label 'production'. "
                "Or run from repo root: python scripts/seed_langfuse_prompts.py"
            ) from e
        raise
    return prompt.compile()
