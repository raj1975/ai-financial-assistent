from langchain_core.language_models.chat_models import BaseChatModel
from src.core.config import get_llm_provider, get_llm_config, get_api_key


def get_llm() -> BaseChatModel:
    """
    Returns the configured LLM instance.
    Switch providers by changing llm.provider in config.yaml.

    Supported providers:
      anthropic — Claude via direct Anthropic API (requires ANTHROPIC_API_KEY)
      google    — Gemini via Google AI (requires GOOGLE_API_KEY)
      bedrock   — Claude via Amazon Bedrock (uses AWS credentials / IAM role;
                  no API key needed when running on AWS infrastructure)
    """
    provider = get_llm_provider()
    cfg = get_llm_config()

    if provider == "anthropic":
        from langchain_anthropic import ChatAnthropic
        return ChatAnthropic(
            model=cfg["model"],
            max_tokens=cfg["max_tokens"],
            temperature=cfg["temperature"],
            anthropic_api_key=get_api_key("anthropic"),
        )

    if provider == "google":
        from langchain_google_genai import ChatGoogleGenerativeAI
        return ChatGoogleGenerativeAI(
            model=cfg["model"],
            max_output_tokens=cfg["max_tokens"],
            temperature=cfg["temperature"],
            google_api_key=get_api_key("google"),
        )

    if provider == "bedrock":
        from langchain_aws import ChatBedrockConverse
        return ChatBedrockConverse(
            model=cfg["model"],
            max_tokens=cfg["max_tokens"],
            temperature=cfg["temperature"],
            region_name=cfg.get("region", "us-east-1"),
            # Credentials are picked up automatically from the environment:
            #   - AWS_ACCESS_KEY_ID / AWS_SECRET_ACCESS_KEY / AWS_SESSION_TOKEN
            #   - IAM role attached to the compute instance (EC2, ECS, App Runner)
            #   - ~/.aws/credentials (local development)
        )

    raise ValueError(
        f"Unsupported LLM provider: '{provider}'. "
        "Valid options are 'anthropic', 'google', or 'bedrock'."
    )
