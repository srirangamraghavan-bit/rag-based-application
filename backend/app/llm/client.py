"""Unified pre-trained LLM client supporting Gemini, OpenAI, Groq (Llama), Mistral, and local Ollama."""
from __future__ import annotations

import json
import logging
import threading
import time
from typing import Dict, Iterator, List, Optional

import requests
from requests.adapters import HTTPAdapter

from app.config import Settings

logger = logging.getLogger(__name__)


class LLMUnavailableError(RuntimeError):
    """Raised when no configured pre-trained LLM provider can be reached."""


class LLMClient:
    """Real pre-trained LLM integration with persistent HTTP pooling and token streaming."""

    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self.provider: str = "unconfigured"
        self.model: str = ""
        self.status_message: str = ""
        self._last_ollama_check: float = 0.0
        self._ollama_ok: bool = False
        self._warmed_up: bool = False

        # Reusable HTTP session with keep-alive connection pooling
        self._http = requests.Session()
        adapter = HTTPAdapter(pool_connections=4, pool_maxsize=8, max_retries=0)
        self._http.mount("http://", adapter)
        self._http.mount("https://", adapter)

        self.resolve_provider()

    def _check_ollama(self, force: bool = False) -> Optional[str]:
        now = time.time()
        if not force and (now - self._last_ollama_check) < 20.0:
            return self.settings.ollama_model if self._ollama_ok else None
        self._last_ollama_check = now
        try:
            resp = self._http.get(f"{self.settings.ollama_base_url}/api/tags", timeout=1.5)
            if resp.status_code == 200:
                data = resp.json()
                models = [m.get("name", "") for m in data.get("models", [])]
                if self.settings.ollama_model in models:
                    self._ollama_ok = True
                    return self.settings.ollama_model
                # Match by prefix if tag omitted
                base = self.settings.ollama_model.split(":")[0]
                for name in models:
                    if name.startswith(base):
                        self._ollama_ok = True
                        return name
                if models:
                    self._ollama_ok = True
                    return models[0]
            self._ollama_ok = False
        except Exception:
            self._ollama_ok = False
        return None

    def resolve_provider(self) -> None:
        pref = self.settings.llm_provider

        if pref == "gemini" and self.settings.gemini_api_key:
            self.provider, self.model = "gemini", self.settings.gemini_model
            self.status_message = "Configured (Google Gemini API)"
            return
        if pref == "openai" and self.settings.openai_api_key:
            self.provider, self.model = "openai", self.settings.openai_model
            self.status_message = "Configured (OpenAI API)"
            return
        if pref == "groq" and self.settings.groq_api_key:
            self.provider, self.model = "groq", self.settings.groq_model
            self.status_message = "Configured (Groq Llama API)"
            return
        if pref == "mistral" and self.settings.mistral_api_key:
            self.provider, self.model = "mistral", self.settings.mistral_model
            self.status_message = "Configured (Mistral API)"
            return
        if pref == "ollama":
            found = self._check_ollama(force=True)
            if found:
                self.provider, self.model = "ollama", found
                self.status_message = f"Connected to local Ollama ({found})"
            else:
                self.provider, self.model = "ollama", self.settings.ollama_model
                self.status_message = (
                    f"Ollama configured ({self.settings.ollama_base_url}) but server is not currently running."
                )
            return

        # Auto selection order: configured cloud API keys first, then local Ollama
        if self.settings.gemini_api_key:
            self.provider, self.model = "gemini", self.settings.gemini_model
            self.status_message = "Auto-selected Google Gemini API"
        elif self.settings.openai_api_key:
            self.provider, self.model = "openai", self.settings.openai_model
            self.status_message = "Auto-selected OpenAI API"
        elif self.settings.groq_api_key:
            self.provider, self.model = "groq", self.settings.groq_model
            self.status_message = "Auto-selected Groq (Llama) API"
        elif self.settings.mistral_api_key:
            self.provider, self.model = "mistral", self.settings.mistral_model
            self.status_message = "Auto-selected Mistral API"
        else:
            found = self._check_ollama(force=True)
            if found:
                self.provider, self.model = "ollama", found
                self.status_message = f"Auto-selected local Ollama ({found})"
            else:
                self.provider, self.model = "unconfigured", ""
                self.status_message = (
                    "No active LLM credentials found. Add GEMINI_API_KEY / OPENAI_API_KEY / GROQ_API_KEY / "
                    "MISTRAL_API_KEY to backend/.env or start local Ollama (`ollama serve`)."
                )

    def info(self) -> Dict[str, object]:
        # Re-check if currently unconfigured or ollama might have started
        if self.provider == "unconfigured" or (self.provider == "ollama" and not self._ollama_ok):
            self.resolve_provider()
        configured = self.provider != "unconfigured" and (
            self.provider != "ollama" or self._ollama_ok
        )
        return {
            "provider": self.provider,
            "model": self.model,
            "configured": configured,
            "message": self.status_message,
        }

    def generate(
        self,
        system_prompt: str,
        messages: List[Dict[str, str]],
        temperature: Optional[float] = None,
        max_tokens: Optional[int] = None,
    ) -> str:
        temp = self.settings.llm_temperature if temperature is None else temperature
        max_tok = self.settings.llm_max_tokens if max_tokens is None else max_tokens

        if self.provider == "unconfigured":
            self.resolve_provider()
        if self.provider == "unconfigured":
            raise LLMUnavailableError(self.status_message)

        if self.provider == "gemini":
            return self._call_gemini(system_prompt, messages, temp, max_tok)
        if self.provider == "openai":
            return self._call_openai_compat(
                base_url="https://api.openai.com/v1",
                api_key=self.settings.openai_api_key,
                model=self.model,
                system_prompt=system_prompt,
                messages=messages,
                temperature=temp,
                max_tokens=max_tok,
            )
        if self.provider == "groq":
            return self._call_openai_compat(
                base_url="https://api.groq.com/openai/v1",
                api_key=self.settings.groq_api_key,
                model=self.model,
                system_prompt=system_prompt,
                messages=messages,
                temperature=temp,
                max_tokens=max_tok,
            )
        if self.provider == "mistral":
            return self._call_openai_compat(
                base_url="https://api.mistral.ai/v1",
                api_key=self.settings.mistral_api_key,
                model=self.model,
                system_prompt=system_prompt,
                messages=messages,
                temperature=temp,
                max_tokens=max_tok,
            )
        if self.provider == "ollama":
            return self._call_ollama(system_prompt, messages, temp, max_tok)

        raise LLMUnavailableError(f"Unsupported LLM provider: {self.provider}")

    def _call_gemini(
        self,
        system_prompt: str,
        messages: List[Dict[str, str]],
        temperature: float,
        max_tokens: int,
    ) -> str:
        url = (
            f"https://generativelanguage.googleapis.com/v1beta/models/"
            f"{self.model}:generateContent?key={self.settings.gemini_api_key}"
        )
        contents = []
        for m in messages:
            role = "model" if m["role"] == "assistant" else "user"
            contents.append({"role": role, "parts": [{"text": m["content"]}]})

        payload = {
            "system_instruction": {"parts": [{"text": system_prompt}]},
            "contents": contents,
            "generationConfig": {
                "temperature": temperature,
                "maxOutputTokens": max_tokens,
            },
        }
        return self._post_with_retry(
            url,
            headers={"Content-Type": "application/json"},
            payload=payload,
            extractor=lambda d: d["candidates"][0]["content"]["parts"][0]["text"],
            provider_name="Gemini",
        )

    def _call_openai_compat(
        self,
        base_url: str,
        api_key: str,
        model: str,
        system_prompt: str,
        messages: List[Dict[str, str]],
        temperature: float,
        max_tokens: int,
    ) -> str:
        url = f"{base_url.rstrip('/')}/chat/completions"
        full_messages = [{"role": "system", "content": system_prompt}] + messages
        payload = {
            "model": model,
            "messages": full_messages,
            "temperature": temperature,
            "max_tokens": max_tokens,
        }
        return self._post_with_retry(
            url,
            headers={
                "Content-Type": "application/json",
                "Authorization": f"Bearer {api_key}",
            },
            payload=payload,
            extractor=lambda d: d["choices"][0]["message"]["content"],
            provider_name=self.provider.capitalize(),
        )

    def warmup_async(self) -> None:
        """Non-blocking background warmup so Ollama loads Gemma 4 once at boot and keeps it hot."""
        if self._warmed_up or self.provider != "ollama" or not self._ollama_ok:
            return
        self._warmed_up = True

        def _warm() -> None:
            try:
                self._http.post(
                    f"{self.settings.ollama_base_url}/api/chat",
                    json={
                        "model": self.model,
                        "messages": [{"role": "user", "content": "ok"}],
                        "stream": False,
                        "think": False,
                        "keep_alive": "30m",
                        "options": {"temperature": 0.0, "num_predict": 1},
                    },
                    timeout=self.settings.llm_timeout_seconds,
                )
                logger.info("Ollama model '%s' pre-warmed (keep_alive=30m).", self.model)
            except Exception as exc:
                logger.debug("Ollama background warmup skipped: %s", exc)

        threading.Thread(target=_warm, daemon=True, name="ollama-warmup").start()

    def generate_stream(
        self,
        system_prompt: str,
        messages: List[Dict[str, str]],
        temperature: Optional[float] = None,
        max_tokens: Optional[int] = None,
    ) -> Iterator[str]:
        """Yield generated text tokens in real time (true streaming for Ollama, single chunk otherwise)."""
        temp = self.settings.llm_temperature if temperature is None else temperature
        max_tok = self.settings.llm_max_tokens if max_tokens is None else max_tokens

        if self.provider == "unconfigured":
            self.resolve_provider()
        if self.provider == "unconfigured":
            raise LLMUnavailableError(self.status_message)

        if self.provider != "ollama":
            yield self.generate(system_prompt, messages, temperature=temp, max_tokens=max_tok)
            return

        url = f"{self.settings.ollama_base_url}/api/chat"
        full_messages = [{"role": "system", "content": system_prompt}] + messages
        payload = {
            "model": self.model,
            "messages": full_messages,
            "stream": True,
            "think": False,
            "keep_alive": "30m",
            "options": {
                "temperature": temp,
                "num_predict": max_tok,
            },
        }
        try:
            with self._http.post(
                url,
                json=payload,
                stream=True,
                timeout=self.settings.llm_timeout_seconds,
            ) as resp:
                if resp.status_code != 200:
                    raise LLMUnavailableError(f"Ollama returned HTTP {resp.status_code}: {resp.text[:300]}")
                for raw_line in resp.iter_lines(decode_unicode=True):
                    if not raw_line:
                        continue
                    try:
                        chunk = json.loads(raw_line)
                    except json.JSONDecodeError:
                        continue
                    token = chunk.get("message", {}).get("content", "")
                    if token:
                        yield token
                    if chunk.get("done"):
                        break
        except requests.ReadTimeout as exc:
            raise LLMUnavailableError(
                f"Ollama model '{self.model}' timed out after {self.settings.llm_timeout_seconds}s."
            ) from exc
        except requests.RequestException as exc:
            self._ollama_ok = False
            raise LLMUnavailableError(
                f"Could not connect to local Ollama at {self.settings.ollama_base_url}. Details: {exc}"
            ) from exc

    def _call_ollama(
        self,
        system_prompt: str,
        messages: List[Dict[str, str]],
        temperature: float,
        max_tokens: int,
    ) -> str:
        url = f"{self.settings.ollama_base_url}/api/chat"
        full_messages = [{"role": "system", "content": system_prompt}] + messages
        payload = {
            "model": self.model,
            "messages": full_messages,
            "stream": False,
            "think": False,
            "keep_alive": "30m",
            "options": {
                "temperature": temperature,
                "num_predict": max_tokens,
            },
        }
        try:
            resp = self._http.post(url, json=payload, timeout=self.settings.llm_timeout_seconds)
            if resp.status_code != 200:
                raise LLMUnavailableError(f"Ollama returned HTTP {resp.status_code}: {resp.text[:300]}")
            data = resp.json()
            text = data.get("message", {}).get("content", "").strip()
            if not text:
                raise LLMUnavailableError("Ollama returned an empty response.")
            return text
        except requests.ReadTimeout as exc:
            raise LLMUnavailableError(
                f"Ollama model '{self.model}' timed out after {self.settings.llm_timeout_seconds}s "
                f"(it may still be loading the 9.6 GB weights into RAM/VRAM). "
                "Try again in a moment, increase LLM_TIMEOUT_SECONDS, or configure a fast cloud API key (e.g., GEMINI_API_KEY) in backend/.env."
            ) from exc
        except requests.RequestException as exc:
            self._ollama_ok = False
            raise LLMUnavailableError(
                f"Could not connect to local Ollama at {self.settings.ollama_base_url}. "
                f"Ensure Ollama is running (`ollama serve`). Details: {exc}"
            ) from exc

    def _post_with_retry(
        self,
        url: str,
        headers: dict,
        payload: dict,
        extractor,
        provider_name: str,
        max_retries: int = 2,
    ) -> str:
        last_err: Optional[Exception] = None
        for attempt in range(max_retries + 1):
            try:
                resp = self._http.post(
                    url,
                    headers=headers,
                    json=payload,
                    timeout=self.settings.llm_timeout_seconds,
                )
                if resp.status_code == 429 and attempt < max_retries:
                    time.sleep(1.5 * (attempt + 1))
                    continue
                if resp.status_code >= 500 and attempt < max_retries:
                    time.sleep(1.0 * (attempt + 1))
                    continue
                if resp.status_code != 200:
                    raise LLMUnavailableError(
                        f"{provider_name} API error (HTTP {resp.status_code}): {resp.text[:300]}"
                    )
                data = resp.json()
                text = str(extractor(data)).strip()
                if not text:
                    raise LLMUnavailableError(f"{provider_name} returned an empty response.")
                return text
            except LLMUnavailableError:
                raise
            except Exception as exc:
                last_err = exc
                if attempt < max_retries:
                    time.sleep(1.0 * (attempt + 1))
                    continue
        raise LLMUnavailableError(f"{provider_name} API request failed: {last_err}")
