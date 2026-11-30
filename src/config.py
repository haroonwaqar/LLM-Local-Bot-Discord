import os
from pathlib import Path

from dotenv import load_dotenv
from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict

load_dotenv()


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    bot_token: str = Field(default="", validation_alias="BOT_TOKEN")
    tavily_api: str = Field(default="", validation_alias="Tavily_API")

    ollama_base_url: str = "http://localhost:11434/v1"
    ollama_api_key: str = "ollama"
    chat_model: str = "llama3.1:8b"
    router_model: str = "llama3.2:1b"
    embed_model: str = "nomic-embed-text"

    chroma_path: str = "./data/chroma"
    docs_path: str = "./data/docs"
    sqlite_path: str = "./data/history.db"
    rag_top_k: int = 4

    @property
    def chroma_dir(self) -> Path:
        return Path(self.chroma_path)

    @property
    def docs_dir(self) -> Path:
        return Path(self.docs_path)


settings = Settings()
if not settings.bot_token:
    settings.bot_token = os.getenv("BOT_TOKEN", "")
if not settings.tavily_api:
    settings.tavily_api = os.getenv("Tavily_API", "")
