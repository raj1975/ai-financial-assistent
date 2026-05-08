from langchain_core.language_models.chat_models import BaseChatModel
from src.core.config import get_llm_provider, get_llm_config, get_api_key


def get_llm() -> BaseChatModel:
    """
    Returns the configured LLM instance.
    Switch providers by changing llm.provider in config.yaml.
    """
    provider = get_llm_provider()
    cfg = get_llm_config()

    # claud.ai
    if provider == "anthropic":
        from langchain_anthropic import ChatAnthropic
        return ChatAnthropic(
            model=cfg["model"],
            max_tokens=cfg["max_tokens"],
            temperature=cfg["temperature"],
            anthropic_api_key=get_api_key("anthropic"),
        )

    # gemini model
    if provider == "google":
        from langchain_google_genai import ChatGoogleGenerativeAI
        return ChatGoogleGenerativeAI(
            model=cfg["model"],
            max_output_tokens=cfg["max_tokens"],
            temperature=cfg["temperature"],
            google_api_key=get_api_key("google"),
        )

    raise ValueError(
        f"Unsupported LLM provider: '{provider}'. "
        "Valid options are 'anthropic' or 'google'."
    )
