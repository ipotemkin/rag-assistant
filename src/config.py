"""
Конфигурация проекта: .env, ProxyAPI, пути к db и cache.
"""

import os
from pathlib import Path

from dotenv import load_dotenv
from openai import OpenAI

PROJECT_ROOT = Path(__file__).resolve().parent.parent
ENV_PATH = PROJECT_ROOT / ".env"
DB_DIR = PROJECT_ROOT / "db"
CHROMA_DIR = DB_DIR / "chroma_db"
CACHE_DIR = PROJECT_ROOT / "cache"
DEFAULT_CACHE_DB = CACHE_DIR / "api_rag_cache.db"
DEFAULT_DATA_FILE = PROJECT_ROOT / "data" / "docs.txt"

PROXYAPI_BASE_URL = "https://openai.api.proxyapi.ru/v1"
DEFAULT_CHAT_MODEL = "openai/gpt-4o-mini"
DEFAULT_EMBEDDING_MODEL = "openai/text-embedding-3-small"


def load_env() -> None:
    """Загрузка переменных из .env в корне проекта."""
    if ENV_PATH.is_file():
        load_dotenv(ENV_PATH)
    else:
        load_dotenv()


def ensure_db_dir() -> None:
    """Создать каталог db, если его ещё нет."""
    DB_DIR.mkdir(parents=True, exist_ok=True)


def ensure_cache_dir() -> None:
    """Создать каталог cache, если его ещё нет."""
    CACHE_DIR.mkdir(parents=True, exist_ok=True)


def ensure_data_dirs() -> None:
    """Создать каталоги db и cache."""
    ensure_db_dir()
    ensure_cache_dir()


def require_api_key() -> str:
    """Проверить наличие ключа ProxyAPI / OpenAI."""
    load_env()
    api_key = os.getenv("OPENAI_API_KEY", "").strip()
    if not api_key:
        raise ValueError("OPENAI_API_KEY не установлен")
    return api_key


def get_base_url() -> str:
    """Базовый URL OpenAI-совместимого API ProxyAPI."""
    load_env()
    return os.getenv("OPENAI_BASE_URL", PROXYAPI_BASE_URL).strip()


def get_chat_model() -> str:
    """Имя модели для chat completions."""
    load_env()
    return os.getenv("OPENAI_CHAT_MODEL", DEFAULT_CHAT_MODEL).strip()


def get_embedding_model() -> str:
    """Имя модели для embeddings."""
    load_env()
    return os.getenv(
        "OPENAI_EMBEDDING_MODEL",
        DEFAULT_EMBEDDING_MODEL,
    ).strip()


def create_openai_client() -> OpenAI:
    """Клиент OpenAI SDK для ProxyAPI."""
    return OpenAI(
        api_key=require_api_key(),
        base_url=get_base_url(),
    )


def apply_openai_env() -> None:
    """
    Проброс настроек в окружение для RAGAS / langchain-openai.
    """
    load_env()
    api_key = os.getenv("OPENAI_API_KEY", "").strip()
    if api_key:
        os.environ.setdefault("OPENAI_API_KEY", api_key)
    os.environ.setdefault("OPENAI_BASE_URL", get_base_url())
