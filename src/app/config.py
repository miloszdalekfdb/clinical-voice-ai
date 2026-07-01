"""Application configuration from environment variables."""

from pydantic_settings import BaseSettings


class Settings(BaseSettings):
    """Application settings loaded from environment variables."""

    # Azure OpenAI
    azure_openai_endpoint: str = ""
    azure_openai_api_key: str = ""
    azure_openai_api_version: str = "2024-02-15-preview"
    azure_openai_model: str = "gpt-5"

    # Gemini
    gemini_api_key: str = ""

    # AWS Bedrock / Anthropic
    aws_access_key_id: str = ""
    aws_secret_access_key: str = ""
    aws_region: str = "us-east-1"
    bedrock_model_id: str = "us.anthropic.claude-opus-4-6-v1"

    # Which provider to use
    llm_provider: str = "bedrock"

    model_config = {"env_file": ".env", "extra": "ignore"}


def get_settings() -> Settings:
    """Create and return application settings."""
    return Settings()
