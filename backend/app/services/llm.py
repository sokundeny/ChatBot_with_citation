"""Connection to the online LLM services (Gemini, Groq)."""
import json
import urllib.error
import urllib.request

from ..config import DEFAULT_PROVIDER, ENV_FILE, PROVIDERS, read_api_key

TIMEOUT_SECONDS = 60


class LLMError(Exception):
    """The LLM could not be reached or returned an error."""


def error_message(body: str) -> str:
    """Get the readable part of an error: {"error": {"message": ...}}, sometimes inside a list."""
    try:
        data = json.loads(body)
        data = data[0] if isinstance(data, list) else data
        return data["error"]["message"]
    except (ValueError, KeyError, IndexError, TypeError):
        return body[:300]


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

    def stream(self, messages: list[dict]):
        """Yield the answer piece by piece."""
        body = {"model": self.model, "messages": messages, "stream": True}
        if self.model == PROVIDERS[self.provider]["model"]:
            # The passages already hold the facts, so little thinking is needed. Not every model accepts this.
            body["reasoning_effort"] = "low"
        request = urllib.request.Request(f"{self.url}/chat/completions", data=json.dumps(body).encode("utf-8"), headers={
            "Content-Type": "application/json",
            "Authorization": f"Bearer {self.api_key}",
            "User-Agent": "python-client/1.0",  # some services block Python's default one
        })
        try:
            with urllib.request.urlopen(request, timeout=TIMEOUT_SECONDS) as response:
                for line in response:  # each line is "data: {...}"; the last one is "data: [DONE]"
                    line = line.decode("utf-8").strip()
                    if not line.startswith("data:"):
                        continue
                    data = line.removeprefix("data:").strip()
                    if data == "[DONE]":
                        break
                    part = json.loads(data)
                    if "error" in part:  # errors can also arrive after the answer has started
                        raise LLMError(f"{self.provider} error: {error_message(data)}")
                    for choice in part.get("choices", []):
                        if text := (choice.get("delta") or {}).get("content"):
                            yield text
        except urllib.error.HTTPError as error:
            detail = error_message(error.read().decode("utf-8", errors="replace"))
            if error.code == 429:
                detail = f"free limit reached. Wait a minute, or try the other --provider. ({detail})"
            raise LLMError(f"{self.provider} error {error.code}: {detail}") from error
        except TimeoutError as error:
            raise LLMError(f"{self.provider} did not answer in time. The model {self.model} may be overloaded: "
                           "try again later, or use another provider.") from error
        except OSError as error:  # includes URLError
            raise LLMError(f"Cannot reach {self.provider} ({error}). Check the internet connection.") from error

    def complete(self, messages: list[dict]) -> str:
        return "".join(self.stream(messages)).strip()
