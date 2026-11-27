"""Local LLM through Ollama's HTTP API (https://ollama.com). Free, offline, runs on your GPU."""
import json
import socket
import urllib.error
import urllib.request

from django.conf import settings

from .base import GenerationError, GenerationUnavailable, LLMBackend
from .prompt import SCHEMA


class OllamaBackend(LLMBackend):
    name = "ollama"

    def __init__(self, url: str | None = None, model: str | None = None, timeout: float | None = None):
        self.url = (url or settings.OLLAMA_URL).rstrip("/")
        self.model = model or settings.OLLAMA_MODEL
        self.timeout = timeout or settings.OLLAMA_TIMEOUT

    def complete(self, system: str, user: str) -> str:
        body = json.dumps({
            "model": self.model,
            "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}],
            "stream": False,
            "format": SCHEMA,   # structured output: the server constrains the reply to this schema
            "options": {"temperature": 0.7, "num_predict": 1200},
        }).encode()
        request = urllib.request.Request(f"{self.url}/api/chat", data=body, headers={"Content-Type": "application/json"})
        try:
            with urllib.request.urlopen(request, timeout=self.timeout) as response:
                payload = json.load(response)
        except urllib.error.HTTPError as exc:
            if exc.code == 404:
                raise GenerationUnavailable(
                    f'The model "{self.model}" is not downloaded. Run: ollama pull {self.model}') from exc
            raise GenerationError(f"Ollama returned HTTP {exc.code}.") from exc
        except (socket.timeout, TimeoutError) as exc:
            raise GenerationError("The model took too long to answer. Try again; the first call loads the model.") from exc
        except urllib.error.URLError as exc:
            if isinstance(exc.reason, (socket.timeout, TimeoutError)):
                raise GenerationError("The model took too long to answer. Try again; the first call loads the model.") from exc
            raise GenerationUnavailable(
                f"Can't reach Ollama at {self.url}. Install it from ollama.com and start it.") from exc
        except ValueError as exc:
            raise GenerationError("Ollama sent a reply that is not valid JSON.") from exc
        content = (payload.get("message") or {}).get("content")
        if not isinstance(content, str) or not content.strip():
            raise GenerationError("The model sent an empty reply.")
        return content

    def unload(self) -> None:
        """Ask Ollama to drop the model from GPU memory now (keep_alive 0). Used before drawing the dish image."""
        body = json.dumps({"model": self.model, "keep_alive": 0}).encode()
        request = urllib.request.Request(f"{self.url}/api/generate", data=body, headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(request, timeout=10):
            pass
