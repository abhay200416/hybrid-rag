from pathlib import Path

from pydantic import AliasChoices, Field
from pydantic_settings import BaseSettings, SettingsConfigDict

ENV_PATH = Path(__file__).resolve().parent.parent / ".env"


class Settings(BaseSettings):
    """Application configuration and secrets loaded from environment and .env."""

    model_config = SettingsConfigDict(
        env_file=ENV_PATH,
        env_file_encoding="utf-8",
        extra="ignore",
    )

    # Application
    name: str = "hybrid_rag"
    version: str = "0.01"
    type: str = "production"

    # Model providers (supports both standard spelling and current .env typo)
    google_api_key: str = Field(
        validation_alias=AliasChoices("google_api_key", "Googel_api_key"),
        repr=False,
    )
    groq_api_key: str = Field(repr=False)
    google_model: str = Field(
        validation_alias=AliasChoices("google_model", "googel_model"),
    )
    
    nvidia_api_key: str = Field(default="", repr=False)
    nvidia_embedding_model: str = ""

    groq_model: str

    reranker_model: str

    chunking_size: int
    chunking_overlap: int
    sementic_search_k: int
    keyword_matching_k: int
    reranker_top_n: int

    redis_url: str

    # Tracing
    langfuse_secret_key: str = Field(repr=False)
    langfuse_public_key: str
    langfuse_base_url: str


settings = Settings()
