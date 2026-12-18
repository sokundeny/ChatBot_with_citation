"""Connection to the online LLM services (Gemini, Groq) through LangChain."""
import openai
from langchain_openai import ChatOpenAI

from ..config import DEFAULT_PROVIDER, ENV_FILE, PROVIDERS, read_api_key

TIMEOUT_SECONDS = 60


class LLMError(Exception):
    """The LLM could not be reached or returned an error."""


def error_message(error: openai.APIError) -> str:
    """Get the readable part of an error: {"error": {"message": ...}}, sometimes inside a list."""
    body = error.body
    body = body[0] if isinstance(body, list) and body else body
    if isinstance(body, dict):
        body = body.get("error", body)
        if isinstance(body, dict) and body.get("message"):
            return str(body["message"])
    if isinstance(error, openai.APIStatusError) and error.response.text:
        return error.response.text[:300]
    return str(error.message)[:300]


class OnlineLLM:
    def __init__(self, provider: str = DEFAULT_PROVIDER, model: str | None = None, api_key: str | None = None,
                 url: str | None = None):
        settings = PROVIDERS[provider]
        self.provider = provider
        self.model = model or settings["model"]
        self.url = url or settings["url"]
        self.api_key = api_key or read_api_key(settings["key_name"])
        if not self.api_key:
            raise LLMError(f"No API key for {provider}. Create a free key at {settings['key_page']} and add this "
                           f"line to {ENV_FILE}:\n{settings['key_name']}=your-key")
        # Both services accept OpenAI-style requests, so LangChain's OpenAI chat model works for each.
        self.chat_model = ChatOpenAI(
            model=self.model,
            base_url=self.url,
            api_key=self.api_key,
            timeout=TIMEOUT_SECONDS,
            max_retries=0,  # report problems at once; the user can ask again
            # The passages already hold the facts, so little thinking is needed. Not every model accepts this.
            reasoning_effort="low" if self.model == settings["model"] else None,
        )

    def stream(self, messages: list[dict]):
        """Yield the answer piece by piece. `messages` are {"role": ..., "content": ...} dicts."""
        try:
            for chunk in self.chat_model.stream(messages):
                if isinstance(chunk.content, str) and chunk.content:
                    yield chunk.content
        except openai.APITimeoutError as error:
            raise LLMError(f"{self.provider} did not answer in time. The model {self.model} may be overloaded: "
                           "try again later, or use another provider.") from error
        except openai.APIConnectionError as error:
            raise LLMError(f"Cannot reach {self.provider} ({error.__cause__ or error}). "
                           "Check the internet connection.") from error
        except openai.APIStatusError as error:
            detail = error_message(error)
            if error.status_code == 429:
                detail = f"free limit reached. Wait a minute, or try the other provider. ({detail})"
            raise LLMError(f"{self.provider} error {error.status_code}: {detail}") from error
        except openai.APIError as error:  # errors can also arrive after the answer has started
            raise LLMError(f"{self.provider} error: {error_message(error)}") from error

    def complete(self, messages: list[dict]) -> str:
        return "".join(self.stream(messages)).strip()
