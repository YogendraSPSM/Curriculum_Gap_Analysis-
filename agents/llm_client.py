"""Shared LLM Client Factory for Atlas Project 8 (Phase 4).

Provides a unified, LangChain-compatible chat model interface (BaseChatModel)
supporting two selectable LLM providers configured via .env:
  1. NVIDIA NIM / API endpoints (nvidia/nemotron-3-ultra-550b-a55b)
  2. Google Gemini via official google-genai SDK (gemini-3.8-flash)

All three agents (Content Mapper, Standards Comparator, Report Generator)
connect exclusively through get_shared_llm(). Provider switching is managed
solely within config.py and .env (LLM_PROVIDER), with zero modifications to agent logic.
"""

from __future__ import annotations
import asyncio
from collections import deque
import json
import logging
import random
import re
import threading
import time
from typing import Any, Callable, Dict, List, Optional, Tuple, Type, TypeVar, Union
from pydantic import BaseModel, Field
import httpx
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import (
    AIMessage,
    BaseMessage,
    ChatMessage,
    FunctionMessage,
    HumanMessage,
    SystemMessage,
    ToolMessage,
)
from langchain_core.outputs import ChatGeneration, ChatResult

import config

logger = logging.getLogger(__name__)

T = TypeVar("T", bound=BaseModel)


class GeminiEvaluationError(RuntimeError):
    """Raised when a Gemini evaluation request fails due to rate limits, API errors, or service unavailability."""
    def __init__(self, message: str, status_code: Optional[int] = None, original_error: Optional[Exception] = None):
        super().__init__(message)
        self.status_code = status_code
        self.original_error = original_error


class GeminiRateLimiter:
    """Thread-safe and asyncio-safe rolling 60-second rate limiter for Google Gemini API.

    Enforces that no more than `requests_per_minute` (safe default 10 RPM) outgoing
    attempts occur in any rolling 60-second window, while serializing requests
    to prevent bursts.
    """
    _instance: Optional[GeminiRateLimiter] = None
    _lock = threading.Lock()

    def __init__(
        self,
        requests_per_minute: int = 10,
        time_fn: Callable[[], float] = time.time,
        sleep_fn: Callable[[float], None] = time.sleep,
        async_sleep_fn: Optional[Callable[[float], Any]] = None
    ):
        self.rpm = max(1, requests_per_minute)
        self.time_fn = time_fn
        self.sleep_fn = sleep_fn
        self.async_sleep_fn = async_sleep_fn
        self.window_seconds = 60.0
        self.min_interval = self.window_seconds / self.rpm
        self.timestamps: deque[float] = deque()
        self.last_request_time = 0.0
        self._state_lock = threading.Lock()

    @classmethod
    def get_instance(cls, requests_per_minute: Optional[int] = None) -> GeminiRateLimiter:
        with cls._lock:
            if cls._instance is None:
                rpm = requests_per_minute or getattr(config, "GEMINI_REQUESTS_PER_MINUTE", 10)
                cls._instance = cls(requests_per_minute=rpm)
            return cls._instance

    @classmethod
    def reset_instance(
        cls,
        requests_per_minute: int = 10,
        time_fn: Callable[[], float] = time.time,
        sleep_fn: Callable[[float], None] = time.sleep
    ) -> GeminiRateLimiter:
        with cls._lock:
            cls._instance = cls(requests_per_minute=requests_per_minute, time_fn=time_fn, sleep_fn=sleep_fn)
            return cls._instance

    def _clean_window(self, now: float) -> None:
        cutoff = now - self.window_seconds
        while self.timestamps and self.timestamps[0] <= cutoff:
            self.timestamps.popleft()

    def acquire(self, is_retry: bool = False, delay_hint: float = 0.0) -> int:
        """Block synchronously until an outgoing request slot is available in the rolling window."""
        with self._state_lock:
            now = self.time_fn()
            self._clean_window(now)

            wait_time = max(0.0, delay_hint)

            if len(self.timestamps) >= self.rpm:
                oldest = self.timestamps[0]
                window_wait = (oldest + self.window_seconds) - now
                if window_wait > wait_time:
                    wait_time = window_wait

            interval_wait = (self.last_request_time + self.min_interval) - now
            if interval_wait > wait_time:
                wait_time = interval_wait

            if wait_time > 0:
                logger.info(
                    f"GeminiRateLimiter: Pacing request (waiting {wait_time:.2f}s). "
                    f"Window: {len(self.timestamps)}/{self.rpm} RPM, is_retry={is_retry}."
                )
                self.sleep_fn(wait_time)
                now = self.time_fn()
                self._clean_window(now)

            self.timestamps.append(now)
            self.last_request_time = now
            return len(self.timestamps)

    async def acquire_async(self, is_retry: bool = False, delay_hint: float = 0.0) -> int:
        """Asynchronously wait until an outgoing request slot is available."""
        now = self.time_fn()
        with self._state_lock:
            self._clean_window(now)
            wait_time = max(0.0, delay_hint)
            if len(self.timestamps) >= self.rpm:
                oldest = self.timestamps[0]
                window_wait = (oldest + self.window_seconds) - now
                if window_wait > wait_time:
                    wait_time = window_wait
            interval_wait = (self.last_request_time + self.min_interval) - now
            if interval_wait > wait_time:
                wait_time = interval_wait

        if wait_time > 0:
            logger.info(
                f"GeminiRateLimiter (async): Pacing request (waiting {wait_time:.2f}s). "
                f"Window: {len(self.timestamps)}/{self.rpm} RPM, is_retry={is_retry}."
            )
            if self.async_sleep_fn:
                await self.async_sleep_fn(wait_time)
            else:
                await asyncio.sleep(wait_time)

        with self._state_lock:
            now = self.time_fn()
            self._clean_window(now)
            self.timestamps.append(now)
            self.last_request_time = now
            return len(self.timestamps)


def extract_retry_delay(error: Exception) -> float:
    """Extract server-provided retry delay in seconds from Google API error details or headers."""
    try:
        details = getattr(error, "details", None)
        if isinstance(details, dict):
            inner_details = details.get("error", {}).get("details", [])
        elif isinstance(details, list):
            inner_details = details
        else:
            inner_details = []
        for item in inner_details:
            if isinstance(item, dict) and "retryDelay" in item:
                delay_str = str(item["retryDelay"])
                m = re.search(r"(\d+(?:\.\d+)?)", delay_str)
                if m:
                    return float(m.group(1))
    except Exception:
        pass

    err_str = str(error)
    m = re.search(r"retryDelay['\"]?:\s*['\"]?(\d+(?:\.\d+)?)s?", err_str)
    if m:
        return float(m.group(1))

    m_after = re.search(r"retry[\s_-]*after:?\s*(\d+(?:\.\d+)?)s?", err_str, re.IGNORECASE)
    if m_after:
        return float(m_after.group(1))

    return 0.0


def _is_rate_limit_error(e: Exception) -> bool:
    err_str = str(e).upper()
    code = getattr(e, "code", None)
    return code == 429 or "RESOURCE_EXHAUSTED" in err_str or "429" in err_str or "RATE_LIMIT" in err_str or "QUOTA" in err_str


def _is_service_unavailable_error(e: Exception) -> bool:
    err_str = str(e).upper()
    code = getattr(e, "code", None)
    return code == 503 or "UNAVAILABLE" in err_str or "503" in err_str or "HIGH DEMAND" in err_str or "CAPACITY" in err_str


def _is_non_retryable_error(e: Exception) -> bool:
    code = getattr(e, "code", None)
    if code in (400, 401, 403, 404):
        return True
    err_str = str(e).upper()
    return "INVALID_ARGUMENT" in err_str or "PERMISSION_DENIED" in err_str or "NOT_FOUND" in err_str


def execute_gemini_call(
    call_fn: Callable[[], Any],
    rate_limiter: GeminiRateLimiter,
    max_transient_retries: int = 2
) -> Any:
    """Execute a synchronous Gemini API call with centralized rate-limiting and bounded retries."""
    delay_hint = 0.0
    last_exc = None

    for attempt in range(max_transient_retries + 1):
        is_retry = attempt > 0
        rate_limiter.acquire(is_retry=is_retry, delay_hint=delay_hint)
        delay_hint = 0.0

        try:
            return call_fn()
        except Exception as e:
            last_exc = e
            if _is_non_retryable_error(e):
                logger.error(f"Non-retryable Gemini error encountered: {e}")
                raise GeminiEvaluationError(f"Gemini non-retryable error: {e}", status_code=getattr(e, "code", None), original_error=e) from e

            if attempt >= max_transient_retries:
                break

            if _is_rate_limit_error(e):
                server_delay = extract_retry_delay(e)
                delay_hint = server_delay if server_delay > 0 else (10.0 + random.uniform(1.0, 3.0))
                logger.warning(
                    f"Gemini HTTP 429 (Resource Exhausted). Server delay={server_delay}s. "
                    f"Scheduling retry {attempt + 1}/{max_transient_retries} with delay {delay_hint:.1f}s."
                )
            elif _is_service_unavailable_error(e):
                delay_hint = (4.0 * (2 ** attempt)) + random.uniform(0.5, 2.0)
                logger.warning(
                    f"Gemini HTTP 503 (Service Unavailable/High Demand). "
                    f"Scheduling retry {attempt + 1}/{max_transient_retries} with backoff {delay_hint:.1f}s."
                )
            else:
                delay_hint = 3.0 * (attempt + 1)
                logger.warning(
                    f"Gemini transient connection error: {e}. "
                    f"Scheduling retry {attempt + 1}/{max_transient_retries} with delay {delay_hint:.1f}s."
                )

    status_code = getattr(last_exc, "code", None)
    raise GeminiEvaluationError(
        f"Gemini API Error: request failed after {max_transient_retries + 1} attempts: {last_exc}",
        status_code=status_code,
        original_error=last_exc
    ) from last_exc


async def execute_gemini_call_async(
    call_coro_fn: Callable[[], Any],
    rate_limiter: GeminiRateLimiter,
    max_transient_retries: int = 2
) -> Any:
    """Execute an asynchronous Gemini API call with centralized rate-limiting and bounded retries."""
    delay_hint = 0.0
    last_exc = None

    for attempt in range(max_transient_retries + 1):
        is_retry = attempt > 0
        await rate_limiter.acquire_async(is_retry=is_retry, delay_hint=delay_hint)
        delay_hint = 0.0

        try:
            return await call_coro_fn()
        except Exception as e:
            last_exc = e
            if _is_non_retryable_error(e):
                logger.error(f"Non-retryable Gemini async error encountered: {e}")
                raise GeminiEvaluationError(f"Gemini non-retryable error: {e}", status_code=getattr(e, "code", None), original_error=e) from e

            if attempt >= max_transient_retries:
                break

            if _is_rate_limit_error(e):
                server_delay = extract_retry_delay(e)
                delay_hint = server_delay if server_delay > 0 else (10.0 + random.uniform(1.0, 3.0))
                logger.warning(
                    f"Gemini Async HTTP 429. Server delay={server_delay}s. "
                    f"Scheduling retry {attempt + 1}/{max_transient_retries} with delay {delay_hint:.1f}s."
                )
            elif _is_service_unavailable_error(e):
                delay_hint = (4.0 * (2 ** attempt)) + random.uniform(0.5, 2.0)
                logger.warning(
                    f"Gemini Async HTTP 503. "
                    f"Scheduling retry {attempt + 1}/{max_transient_retries} with backoff {delay_hint:.1f}s."
                )
            else:
                delay_hint = 3.0 * (attempt + 1)
                logger.warning(
                    f"Gemini Async transient connection error: {e}. "
                    f"Scheduling retry {attempt + 1}/{max_transient_retries} with delay {delay_hint:.1f}s."
                )

    status_code = getattr(last_exc, "code", None)
    raise GeminiEvaluationError(
        f"Gemini Async API request failed after {max_transient_retries + 1} attempts: {last_exc}",
        status_code=status_code,
        original_error=last_exc
    ) from last_exc


def _convert_message_to_dict(message: BaseMessage) -> Dict[str, Any]:
    """Convert LangChain message types to standard OpenAI/NVIDIA API dictionaries."""
    if isinstance(message, SystemMessage):
        return {"role": "system", "content": message.content}
    elif isinstance(message, HumanMessage):
        return {"role": "user", "content": message.content}
    elif isinstance(message, AIMessage):
        return {"role": "assistant", "content": message.content}
    elif isinstance(message, ChatMessage):
        return {"role": message.role, "content": message.content}
    elif isinstance(message, (FunctionMessage, ToolMessage)):
        return {"role": "tool", "content": message.content}
    return {"role": "user", "content": str(message.content)}


class NvidiaChatModel(BaseChatModel):
    """LangChain-compatible Chat Model for NVIDIA NIM / OpenAI-compatible endpoints."""

    model_name: str = Field(default=config.NVIDIA_MODEL)
    base_url: str = Field(default=config.NVIDIA_BASE_URL)
    api_key: str = Field(default=config.NVIDIA_API_KEY)
    temperature: float = Field(default=config.NVIDIA_TEMPERATURE)
    max_tokens: int = Field(default=config.NVIDIA_MAX_TOKENS)
    timeout: float = Field(default=90.0)

    @property
    def _llm_type(self) -> str:
        return "nvidia_chat_model"

    def _generate(
        self,
        messages: List[BaseMessage],
        stop: Optional[List[str]] = None,
        run_manager: Optional[Any] = None,
        **kwargs: Any,
    ) -> ChatResult:
        """Synchronously execute a chat completion request to the NVIDIA API."""
        if not self.api_key:
            raise ValueError(
                "NVIDIA_API_KEY is not set. Please ensure it is present in .env."
            )

        api_messages = [_convert_message_to_dict(m) for m in messages]
        endpoint = f"{self.base_url.rstrip('/')}/chat/completions"
        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
        }
        payload = {
            "model": self.model_name,
            "messages": api_messages,
            "temperature": kwargs.get("temperature", self.temperature),
            "max_tokens": kwargs.get("max_tokens", self.max_tokens),
        }
        if stop:
            payload["stop"] = stop

        try:
            with httpx.Client(timeout=self.timeout) as client:
                response = client.post(endpoint, headers=headers, json=payload)
                if response.status_code != 200:
                    raise RuntimeError(
                        f"NVIDIA API Error (HTTP {response.status_code}): {response.text}"
                    )
                data = response.json()
        except httpx.HTTPError as e:
            raise RuntimeError(f"NVIDIA API connection error: {e}") from e

        choice = data["choices"][0]
        content = choice["message"].get("content") or ""
        reasoning = choice["message"].get("reasoning_content")

        generation_info = {
            "finish_reason": choice.get("finish_reason"),
            "model_name": data.get("model", self.model_name),
            "usage": data.get("usage", {}),
            "provider": "nvidia",
        }
        if reasoning:
            generation_info["reasoning_content"] = reasoning

        message = AIMessage(content=content, response_metadata=generation_info)
        generation = ChatGeneration(message=message, generation_info=generation_info)
        return ChatResult(generations=[generation])

    async def _agenerate(
        self,
        messages: List[BaseMessage],
        stop: Optional[List[str]] = None,
        run_manager: Optional[Any] = None,
        **kwargs: Any,
    ) -> ChatResult:
        """Asynchronously execute a chat completion request to the NVIDIA API."""
        if not self.api_key:
            raise ValueError(
                "NVIDIA_API_KEY is not set. Please ensure it is present in .env."
            )

        api_messages = [_convert_message_to_dict(m) for m in messages]
        endpoint = f"{self.base_url.rstrip('/')}/chat/completions"
        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
        }
        payload = {
            "model": self.model_name,
            "messages": api_messages,
            "temperature": kwargs.get("temperature", self.temperature),
            "max_tokens": kwargs.get("max_tokens", self.max_tokens),
        }
        if stop:
            payload["stop"] = stop

        try:
            async with httpx.AsyncClient(timeout=self.timeout) as client:
                response = await client.post(endpoint, headers=headers, json=payload)
                if response.status_code != 200:
                    raise RuntimeError(
                        f"NVIDIA API Error (HTTP {response.status_code}): {response.text}"
                    )
                data = response.json()
        except httpx.HTTPError as e:
            raise RuntimeError(f"NVIDIA API connection error: {e}") from e

        choice = data["choices"][0]
        content = choice["message"].get("content") or ""
        reasoning = choice["message"].get("reasoning_content")

        generation_info = {
            "finish_reason": choice.get("finish_reason"),
            "model_name": data.get("model", self.model_name),
            "usage": data.get("usage", {}),
            "provider": "nvidia",
        }
        if reasoning:
            generation_info["reasoning_content"] = reasoning

        message = AIMessage(content=content, response_metadata=generation_info)
        generation = ChatGeneration(message=message, generation_info=generation_info)
        return ChatResult(generations=[generation])

    def invoke_structured(
        self,
        messages: List[BaseMessage],
        schema: Type[T],
        max_retries: int = 2
    ) -> T:
        """Invoke model with structured prompt instructions and validate output against Pydantic schema."""
        schema_json = json.dumps(schema.model_json_schema(), indent=2)
        instruction = (
            f"\n\nCRITICAL INSTRUCTION: You must respond ONLY with a valid JSON object strictly "
            f"conforming to this JSON Schema:\n{schema_json}\n"
            f"Do not include any explanation, conversational preamble, or markdown tags outside the JSON."
        )

        # Append schema requirement to the last user message or system prompt
        augmented_messages = list(messages)
        if augmented_messages and isinstance(augmented_messages[-1], HumanMessage):
            last_msg = augmented_messages[-1]
            augmented_messages[-1] = HumanMessage(content=last_msg.content + instruction)
        else:
            augmented_messages.append(HumanMessage(content=instruction))

        last_error = None
        for attempt in range(max_retries):
            result = self.invoke(augmented_messages)
            raw_text = result.content.strip()

            # Clean markdown code fences if present
            cleaned = raw_text
            if cleaned.startswith("```json"):
                cleaned = cleaned[7:]
            elif cleaned.startswith("```"):
                cleaned = cleaned[3:]
            if cleaned.endswith("```"):
                cleaned = cleaned[:-3]
            cleaned = cleaned.strip()

            # Attempt JSON regex search if wrapped in text
            if not (cleaned.startswith("{") and cleaned.endswith("}")):
                json_match = re.search(r"(\{.*\})", cleaned, re.DOTALL)
                if json_match:
                    cleaned = json_match.group(1).strip()

            try:
                parsed_data = json.loads(cleaned)
                return schema.model_validate(parsed_data)
            except Exception as e:
                last_error = e
                logger.warning(
                    f"NVIDIA structured validation failed on attempt {attempt + 1}/{max_retries}: {e}. "
                    f"Raw output: {raw_text[:200]}..."
                )
                augmented_messages.append(AIMessage(content=raw_text))
                augmented_messages.append(
                    HumanMessage(content=f"Error parsing JSON: {e}. Please output ONLY valid JSON.")
                )

        raise ValueError(
            f"Failed to obtain valid structured output for schema '{schema.__name__}' after {max_retries} attempts: {last_error}"
        )


def _convert_messages_to_gemini(
    messages: List[BaseMessage]
) -> Tuple[Optional[str], List[Any]]:
    """Convert LangChain messages into Gemini system instruction and contents list.

    Returns:
        (system_instruction_str, contents_list)
    """
    from google.genai import types

    system_parts: List[str] = []
    contents: List[Any] = []

    for msg in messages:
        text_content = str(msg.content)
        if isinstance(msg, SystemMessage):
            system_parts.append(text_content)
        elif isinstance(msg, HumanMessage):
            contents.append(
                types.Content(
                    role="user",
                    parts=[types.Part.from_text(text=text_content)]
                )
            )
        elif isinstance(msg, AIMessage):
            contents.append(
                types.Content(
                    role="model",
                    parts=[types.Part.from_text(text=text_content)]
                )
            )
        elif isinstance(msg, ChatMessage):
            role = "model" if msg.role in ("assistant", "model") else "user"
            contents.append(
                types.Content(
                    role=role,
                    parts=[types.Part.from_text(text=text_content)]
                )
            )
        else:
            contents.append(
                types.Content(
                    role="user",
                    parts=[types.Part.from_text(text=text_content)]
                )
            )

    system_instruction = "\n\n".join(system_parts) if system_parts else None

    # Gemini requires at least one user content part
    if not contents:
        contents.append(
            types.Content(
                role="user",
                parts=[types.Part.from_text(text="Please proceed based on the system instructions.")]
            )
        )

    return system_instruction, contents


class GeminiChatModel(BaseChatModel):
    """LangChain-compatible Chat Model for Google Gemini using official google-genai SDK."""

    model_name: str = Field(default=config.GEMINI_MODEL)
    api_key: str = Field(default=config.GEMINI_API_KEY)
    temperature: float = Field(default=config.GEMINI_TEMPERATURE)
    max_tokens: int = Field(default=config.GEMINI_MAX_OUTPUT_TOKENS)
    timeout: float = Field(default=90.0)

    _client: Optional[Any] = None

    def _get_client(self) -> Any:
        """Create and cache the google-genai Client, disabling SDK-internal retries."""
        if self._client is None:
            from google import genai
            from google.genai import types

            http_opts = types.HttpOptions(
                retry_options=types.HttpRetryOptions(attempts=1),
                timeout=int(self.timeout * 1000)
            )
            self._client = genai.Client(api_key=self.api_key, http_options=http_opts)
        return self._client

    @property
    def _llm_type(self) -> str:
        return "gemini_chat_model"

    def _generate(
        self,
        messages: List[BaseMessage],
        stop: Optional[List[str]] = None,
        run_manager: Optional[Any] = None,
        **kwargs: Any,
    ) -> ChatResult:
        """Synchronously execute a chat completion request to the Google Gemini API."""
        if not self.api_key:
            raise ValueError(
                "GEMINI_API_KEY is not set. Please ensure it is present in .env and LLM_PROVIDER=gemini is configured."
            )

        from google.genai import types

        client = self._get_client()
        system_instruction, contents = _convert_messages_to_gemini(messages)
        limiter = GeminiRateLimiter.get_instance()

        config_kwargs: Dict[str, Any] = {
            "temperature": kwargs.get("temperature", self.temperature),
            "max_output_tokens": kwargs.get("max_tokens", self.max_tokens),
            "automatic_function_calling": types.AutomaticFunctionCallingConfig(disable=True)
        }
        if system_instruction:
            config_kwargs["system_instruction"] = system_instruction
        if stop:
            config_kwargs["stop_sequences"] = stop

        config_obj = types.GenerateContentConfig(**config_kwargs)

        def _do_generate():
            return client.models.generate_content(
                model=self.model_name,
                contents=contents,
                config=config_obj,
            )

        try:
            response = execute_gemini_call(_do_generate, limiter)
        except GeminiEvaluationError:
            raise
        except Exception as e:
            logger.error(f"Gemini API Error ({self.model_name}): {e}", exc_info=True)
            raise GeminiEvaluationError(f"Gemini API Error ({self.model_name}): {e}", original_error=e) from e

        content = response.text or ""
        generation_info = {
            "model_name": self.model_name,
            "provider": "gemini",
        }
        message = AIMessage(content=content, response_metadata=generation_info)
        generation = ChatGeneration(message=message, generation_info=generation_info)
        return ChatResult(generations=[generation])

    async def _agenerate(
        self,
        messages: List[BaseMessage],
        stop: Optional[List[str]] = None,
        run_manager: Optional[Any] = None,
        **kwargs: Any,
    ) -> ChatResult:
        """Asynchronously execute a chat completion request to the Google Gemini API."""
        if not self.api_key:
            raise ValueError(
                "GEMINI_API_KEY is not set. Please ensure it is present in .env and LLM_PROVIDER=gemini is configured."
            )

        from google.genai import types

        client = self._get_client()
        system_instruction, contents = _convert_messages_to_gemini(messages)
        limiter = GeminiRateLimiter.get_instance()

        config_kwargs: Dict[str, Any] = {
            "temperature": kwargs.get("temperature", self.temperature),
            "max_output_tokens": kwargs.get("max_tokens", self.max_tokens),
            "automatic_function_calling": types.AutomaticFunctionCallingConfig(disable=True)
        }
        if system_instruction:
            config_kwargs["system_instruction"] = system_instruction
        if stop:
            config_kwargs["stop_sequences"] = stop

        config_obj = types.GenerateContentConfig(**config_kwargs)

        async def _do_agenerate():
            return await client.aio.models.generate_content(
                model=self.model_name,
                contents=contents,
                config=config_obj,
            )

        try:
            response = await execute_gemini_call_async(_do_agenerate, limiter)
        except GeminiEvaluationError:
            raise
        except Exception as e:
            logger.error(f"Gemini Async API Error ({self.model_name}): {e}", exc_info=True)
            raise GeminiEvaluationError(f"Gemini Async API Error ({self.model_name}): {e}", original_error=e) from e

        content = response.text or ""
        generation_info = {
            "model_name": self.model_name,
            "provider": "gemini",
        }
        message = AIMessage(content=content, response_metadata=generation_info)
        generation = ChatGeneration(message=message, generation_info=generation_info)
        return ChatResult(generations=[generation])

    def invoke_structured(
        self,
        messages: List[BaseMessage],
        schema: Type[T],
        max_retries: int = 2
    ) -> T:
        """Invoke Gemini with native JSON structured output and validate against Pydantic schema."""
        if not self.api_key:
            raise ValueError(
                "GEMINI_API_KEY is not set. Please ensure it is present in .env and LLM_PROVIDER=gemini is configured."
            )

        from google.genai import types

        client = self._get_client()
        system_instruction, contents = _convert_messages_to_gemini(messages)
        limiter = GeminiRateLimiter.get_instance()

        config_obj = types.GenerateContentConfig(
            temperature=self.temperature,
            max_output_tokens=self.max_tokens,
            system_instruction=system_instruction,
            response_mime_type="application/json",
            response_schema=schema,
            automatic_function_calling=types.AutomaticFunctionCallingConfig(disable=True)
        )

        last_error = None
        for attempt in range(max_retries):
            try:
                def _do_generate():
                    return client.models.generate_content(
                        model=self.model_name,
                        contents=contents,
                        config=config_obj,
                    )

                response = execute_gemini_call(_do_generate, limiter)

                raw_text = response.text or ""
                cleaned = raw_text.strip()
                if cleaned.startswith("```json"):
                    cleaned = cleaned[7:]
                elif cleaned.startswith("```"):
                    cleaned = cleaned[3:]
                if cleaned.endswith("```"):
                    cleaned = cleaned[:-3]
                cleaned = cleaned.strip()

                if not (cleaned.startswith("{") and cleaned.endswith("}")):
                    json_match = re.search(r"(\{.*\})", cleaned, re.DOTALL)
                    if json_match:
                        cleaned = json_match.group(1).strip()

                parsed_data = json.loads(cleaned)
                return schema.model_validate(parsed_data)
            except GeminiEvaluationError:
                raise
            except Exception as e:
                last_error = e
                logger.warning(
                    f"Gemini structured output validation failed on attempt {attempt + 1}/{max_retries}: {e}. "
                    f"Provider: gemini, Model: {self.model_name}"
                )
                if attempt < max_retries - 1:
                    contents.append(
                        types.Content(
                            role="user",
                            parts=[types.Part.from_text(
                                text=f"Error validating structured output: {e}. Output MUST strictly be valid JSON conforming to the schema."
                            )]
                        )
                    )

        raise GeminiEvaluationError(
            f"Failed to obtain valid structured output from Gemini ({self.model_name}) for schema '{schema.__name__}' after {max_retries} attempts: {last_error}",
            original_error=last_error
        )


_SHARED_LLM_CACHE: Dict[Tuple[str, Optional[float], Optional[int]], BaseChatModel] = {}


def get_shared_llm(
    temperature: Optional[float] = None,
    max_tokens: Optional[int] = None
) -> BaseChatModel:
    """Factory returning the shared, provider-abstracted LangChain ChatModel.

    Selects between NVIDIA and Google Gemini based on config.get_active_provider()
    (configured via LLM_PROVIDER in .env). Reuses instances to prevent redundant client instantiation.
    """
    provider = config.get_active_provider()
    cache_key = (provider, temperature, max_tokens)

    if cache_key in _SHARED_LLM_CACHE:
        return _SHARED_LLM_CACHE[cache_key]

    if provider == "gemini":
        logger.info(f"Instantiating shared Gemini LLM client (model={config.GEMINI_MODEL})")
        llm = GeminiChatModel(
            model_name=config.GEMINI_MODEL,
            api_key=config.GEMINI_API_KEY,
            temperature=temperature if temperature is not None else config.GEMINI_TEMPERATURE,
            max_tokens=max_tokens if max_tokens is not None else config.GEMINI_MAX_OUTPUT_TOKENS,
        )
    elif provider == "nvidia":
        logger.info(f"Instantiating shared NVIDIA LLM client (model={config.NVIDIA_MODEL})")
        llm = NvidiaChatModel(
            model_name=config.NVIDIA_MODEL,
            base_url=config.NVIDIA_BASE_URL,
            api_key=config.NVIDIA_API_KEY,
            temperature=temperature if temperature is not None else config.NVIDIA_TEMPERATURE,
            max_tokens=max_tokens if max_tokens is not None else config.NVIDIA_MAX_TOKENS,
        )
    else:
        raise ValueError(
            f"Unsupported LLM_PROVIDER '{provider}'. Supported providers are: 'gemini', 'nvidia'."
        )

    _SHARED_LLM_CACHE[cache_key] = llm
    return llm
