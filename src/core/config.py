import os
import yaml
from pathlib import Path
from dotenv import load_dotenv

load_dotenv()

_CONFIG_PATH = Path(__file__).parents[2] / "config.yaml"


def load_config() -> dict:
    with open(_CONFIG_PATH, "r") as f:
        return yaml.safe_load(f)


# Singleton config loaded once at import time
CONFIG = load_config()


def get_llm_provider() -> str:
    return CONFIG["llm"]["provider"]


def get_llm_config() -> dict:
    provider = get_llm_provider()
    return CONFIG["llm"][provider]


def get_rag_config() -> dict:
    return CONFIG["rag"]


def get_market_config() -> dict:
    return CONFIG["market_data"]


def get_agents_config() -> dict:
    return CONFIG["agents"]


def get_workflow_config() -> dict:
    return CONFIG["workflow"]


def get_api_key(provider: str) -> str:
    key_map = {
        "anthropic": "ANTHROPIC_API_KEY",
        "google": "GOOGLE_API_KEY",
        "alpha_vantage": "ALPHA_VANTAGE_API_KEY",
    }
    env_var = key_map.get(provider)
    if not env_var:
        raise ValueError(f"Unknown provider: {provider}")
    value = os.getenv(env_var)
    if not value:
        raise EnvironmentError(
            f"Missing environment variable: {env_var}. "
            f"Copy .env.example to .env and fill in your keys."
        )
    return value
