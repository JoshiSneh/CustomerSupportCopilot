"""
Application configuration management.

This module loads environment variables and provides typed configuration settings
for the Customer Support Copilot application.
"""
from pathlib import Path
from dotenv import load_dotenv
from pydantic import Field, SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict

# Project root is 2 levels up from src/core/config.py
PROJECT_ROOT = Path(__file__).resolve().parents[2]
load_dotenv(PROJECT_ROOT / ".env", override=False)


class ApplicationSettings(BaseSettings):
    """
    Application configuration settings loaded from environment variables.

    All settings can be overridden via .env file or environment variables.
    """

    model_config = SettingsConfigDict(
        env_file=PROJECT_ROOT / ".env",
        env_file_encoding="utf-8",
        extra="ignore",
        case_sensitive=False
    )

    app_name: str = "Customer Support Resolution Copilot"
    api_prefix: str = "/api/v1"

    groq_api_key: SecretStr | None = None
    groq_model_id: str = "openai/gpt-oss-120b"

    aws_region: str = "us-east-1"
    bedrock_llm_model_id: str = "us.anthropic.claude-sonnet-4-5-20250929-v1:0"
    bedrock_embed_model_id: str = "amazon.titan-embed-text-v2:0"

    retrieval_top_k: int = 10
    max_evidence_results: int = Field(default=5, ge=1, le=10)
    max_evidence_chars_per_chunk: int = Field(default=1200, ge=200, le=4000)
    max_ticket_records: int = Field(default=5, ge=1, le=12)

    max_manual_search_calls: int = Field(default=2, ge=1, le=2)
    max_similar_ticket_search_calls: int = Field(default=2, ge=1, le=2)
    max_ticket_lookups_per_request: int = Field(default=1, ge=1, le=1)
    max_subagent_calls: int = Field(default=2, ge=1, le=2)
    max_orchestrator_tool_calls: int = Field(default=8, ge=1, le=8)
    max_orchestrator_model_calls: int = Field(default=5, ge=1, le=5)
    max_specialist_model_calls: int = Field(default=4, ge=1, le=4)

    max_completion_tokens: int = Field(default=1200, ge=256, le=1800)
    context_summary_trigger_tokens: int = Field(default=9000, ge=4000, le=20000)
    context_summary_keep_tokens: int = Field(default=3000, ge=1000, le=8000)
    context_summary_source_tokens: int = Field(default=4000, ge=1000, le=8000)

    local_staff_id: str = "local-support-staff"

    raw_data_dir: Path = PROJECT_ROOT / "data" / "raw"
    staging_data_dir: Path = PROJECT_ROOT / "data" / "staging"
    processed_data_dir: Path = PROJECT_ROOT / "data" / "processed"
    vector_store_dir: Path = PROJECT_ROOT / "vector_store"
    local_data_dir: Path = PROJECT_ROOT / ".local_data"

    @property
    def application_db_path(self) -> Path:
        """Path to the main application SQLite database."""
        return self.local_data_dir / "application.sqlite3"

    @property
    def checkpoint_db_path(self) -> Path:
        """Path to the agent checkpoint SQLite database."""
        return self.local_data_dir / "agent-checkpoints.sqlite3"


settings = ApplicationSettings()
