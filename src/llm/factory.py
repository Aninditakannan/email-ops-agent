from src.config import LLMProvider, Settings
from src.llm.client import LLMClient
from src.llm.providers import AnthropicClient, AzureOpenAIClient, OllamaClient, OpenAIClient


def create_llm_client(settings: Settings) -> LLMClient:
    match settings.llm_provider:
        case LLMProvider.OLLAMA:
            base_url = settings.base_url or "http://localhost:11434"
            return OllamaClient(model=settings.model_name, base_url=base_url)

        case LLMProvider.OPENAI:
            if not settings.api_key:
                raise ValueError("API_KEY required for OpenAI provider")
            return OpenAIClient(
                model=settings.model_name,
                api_key=settings.api_key,
                base_url=settings.base_url,
            )

        case LLMProvider.AZURE_OPENAI:
            if not settings.api_key:
                raise ValueError("API_KEY required for Azure OpenAI provider")
            if not settings.base_url:
                raise ValueError("BASE_URL (Azure endpoint) required for Azure OpenAI provider")
            return AzureOpenAIClient(
                model=settings.model_name,
                api_key=settings.api_key,
                azure_endpoint=settings.base_url,
                api_version=settings.azure_api_version,
            )

        case LLMProvider.ANTHROPIC:
            if not settings.api_key:
                raise ValueError("API_KEY required for Anthropic provider")
            return AnthropicClient(
                model=settings.model_name,
                api_key=settings.api_key,
                base_url=settings.base_url,
            )

        case _:
            raise ValueError(f"Unknown LLM provider: {settings.llm_provider}")
