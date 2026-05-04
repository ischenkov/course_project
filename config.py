from pathlib import Path
from typing import Optional

from pydantic import AliasChoices, Field, SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict

_PROJECT_DIR = Path(__file__).resolve().parent

try:
    from dotenv import load_dotenv

    # Populate os.environ so Langfuse SDK (and other libs) see keys even when only .env exists.
    load_dotenv(_PROJECT_DIR / ".env", override=False)
except ImportError:
    pass


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=str(_PROJECT_DIR / ".env"),
        env_file_encoding="utf-8",
        extra="ignore",
    )

    api_key: SecretStr = Field(validation_alias="OPENAI_API_KEY")
    model_name: str = Field(default="gpt-4o-mini", validation_alias="MODEL_NAME")

    # MCP / ACP HTTP endpoints (include /mcp path for FastMCP streamable HTTP)
    search_mcp_url: str = Field(
        default="http://127.0.0.1:8901/mcp",
        validation_alias="SEARCH_MCP_URL",
    )
    report_mcp_url: str = Field(
        default="http://127.0.0.1:8902/mcp",
        validation_alias="REPORT_MCP_URL",
    )
    acp_base_url: str = Field(
        default="http://127.0.0.1:8903",
        validation_alias="ACP_BASE_URL",
    )
    search_mcp_port: int = Field(default=8901, validation_alias="SEARCH_MCP_PORT")
    report_mcp_port: int = Field(default=8902, validation_alias="REPORT_MCP_PORT")
    acp_port: int = Field(default=8903, validation_alias="ACP_PORT")

    # Langfuse (homework-12 observability). Env names match Langfuse / README.
    langfuse_public_key: Optional[SecretStr] = None
    langfuse_secret_key: Optional[SecretStr] = None
    langfuse_base_url: Optional[str] = Field(
        default=None,
        validation_alias=AliasChoices("LANGFUSE_BASE_URL", "LANGFUSE_HOST"),
    )
    langfuse_user_id: str = Field(default="local-user", validation_alias="LANGFUSE_USER_ID")

    max_search_results: int = 5
    max_snippet_length: int = 500
    max_url_content_length: int = 8000
    output_dir: str = "output"
    max_iterations: int = 10
    agent_recursion_limit: int = 100
    # Inner LangGraph for analyst/critic (tool loops + structured output); 60 is often too low.
    subagent_recursion_limit: int = Field(
        default=120,
        validation_alias=AliasChoices("SUBAGENT_RECURSION_LIMIT", "subagent_recursion_limit"),
    )


# Stable project root for diagnostics (e.g. missing .env).
PROJECT_ROOT = _PROJECT_DIR
