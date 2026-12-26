"""OpenAI-compatible chat client with usage tracking and JSON mode."""
from __future__ import annotations

import hashlib
import json
import time
from dataclasses import dataclass
from threading import Lock
from typing import Any, Dict, List, Optional

from ..utils.logger import get_logger

logger = get_logger(__name__)


class BudgetExceeded(RuntimeError):
    pass


def estimate_tokens(text: str) -> int:
    """Deterministic UTF-8 approximation for OpenAI-compatible providers."""
    return (len(text.encode("utf-8")) + 2) // 3


@dataclass
class Usage:
    prompt_tokens: int = 0
    completion_tokens: int = 0
    total_tokens: int = 0
    calls: int = 0
    estimated_calls: int = 0

    def add(self, prompt: int, completion: int) -> None:
        self.prompt_tokens += prompt
        self.completion_tokens += completion
        self.total_tokens += prompt + completion
        self.calls += 1


class LLMClient:
    """Thin wrapper around the OpenAI SDK pointing at any compatible endpoint."""

    def __init__(
        self,
        model: str = "gpt-4o",
        base_url: Optional[str] = None,
        api_key: Optional[str] = None,
        temperature: float = 0.2,
        max_tokens: int = 2048,
        small_model: Optional[str] = None,
        request_timeout: int = 120,
        offline: bool = False,
        max_calls: Optional[int] = None,
    ):
        if max_calls is not None and (type(max_calls) is not int or max_calls < 1):
            raise ValueError("max_calls must be a positive integer")
        self.max_calls = max_calls
        self.model = model
        self.temperature = temperature
        self.max_tokens = max_tokens
        self.small_model = small_model
        self._lock = Lock()
        self.reset()
        self._client = None
        if offline:
            return
        try:
            from openai import OpenAI

            self._client = OpenAI(
                base_url=base_url or None,
                api_key=api_key or "not-set",
                timeout=request_timeout,
                max_retries=0,  # Account every retry here.
            )
        except Exception as exc:  # pragma: no cover
            logger.warning(f"OpenAI client unavailable: {exc}")

    def reset(self, token_budget: Optional[int] = None) -> None:
        self.usage = Usage()
        self.budget = token_budget
        self.reserved = 0
        self.requests = []
        self.budget_blocked = False
        self.block_reason = ""
        self.started_calls = 0

    def _reserve(self, cost: int, event: dict) -> None:
        with self._lock:
            projected = self.usage.total_tokens + self.reserved + cost
            reason = ""
            if self.max_calls is not None and self.started_calls >= self.max_calls:
                reason = "Call budget exhausted"
            elif self.budget is not None and projected > self.budget:
                reason = "Token budget exhausted"
            if reason:
                self.budget_blocked = True
                self.block_reason = reason
                self.requests.append(dict(event, status="budget_blocked", required=cost, reason=reason))
                raise BudgetExceeded(reason)
            self.started_calls += 1
            self.reserved += cost

    @property
    def available(self) -> bool:
        return self._client is not None

    def chat(
        self,
        messages: List[Dict[str, str]],
        model: Optional[str] = None,
        temperature: Optional[float] = None,
        max_tokens: Optional[int] = None,
        json_mode: bool = False,
        retries: int = 2,
        candidate_id: Optional[str] = None,
    ) -> str:
        if not self.available:
            raise RuntimeError("LLM client is not available (install openai / set API key)")

        kwargs: Dict[str, Any] = dict(
            model=model or self.model,
            messages=messages,
            temperature=self.temperature if temperature is None else temperature,
            max_tokens=max_tokens or self.max_tokens,
        )
        if json_mode:
            kwargs["response_format"] = {"type": "json_object"}

        serialized = json.dumps(messages, ensure_ascii=False)
        prompt = estimate_tokens(serialized)
        prompt_hash = hashlib.sha256(serialized.encode()).hexdigest()
        reserve = prompt + kwargs["max_tokens"]
        for attempt in range(retries + 1):
            event = dict(stage="generate" if candidate_id else "localize",
                         candidate_id=candidate_id, retry=attempt, model=kwargs["model"],
                         prompt_hash=prompt_hash,
                         temperature=kwargs["temperature"], max_tokens=kwargs["max_tokens"])
            self._reserve(reserve, event)
            # An interrupted request may still be billed. Charge the reservation
            # if no response arrived, then reserve again for each retry.
            used_in, used_out = prompt, kwargs["max_tokens"]
            estimated = True
            start = time.monotonic()
            try:
                response = self._client.chat.completions.create(**kwargs)
                content = response.choices[0].message.content or ""
                usage = getattr(response, "usage", None)
                actual_in = getattr(usage, "prompt_tokens", None)
                actual_out = getattr(usage, "completion_tokens", None)
                if isinstance(actual_in, int) and isinstance(actual_out, int):
                    used_in, used_out = actual_in, actual_out
                    estimated = False
                else:
                    used_out = estimate_tokens(content)
                event["status"] = "ok"
                return content
            except Exception as exc:
                event["status"] = type(exc).__name__
                if attempt == retries:
                    raise RuntimeError("LLM chat failed") from exc
            finally:
                with self._lock:
                    self.reserved -= reserve
                    self.usage.add(used_in, used_out)
                    self.usage.estimated_calls += int(estimated)
                    self.requests.append(dict(
                        event, estimated=estimated, prompt_tokens=used_in,
                        completion_tokens=used_out, duration_ms=round((time.monotonic()-start)*1000),
                    ))
            if self.max_calls is None or self.started_calls < self.max_calls:
                time.sleep(1.5 * (attempt + 1))
        raise ValueError("retries must be non-negative")

    def chat_small(self, messages: List[Dict[str, str]], **kwargs: Any) -> str:
        """Use the cheaper small model when configured, else the main one."""
        return self.chat(messages, model=self.small_model or self.model, **kwargs)

    def chat_json(self, messages: List[Dict[str, str]], **kwargs: Any) -> Dict[str, Any]:
        raw = self.chat(messages, json_mode=True, **kwargs)
        try:
            return json.loads(raw)
        except json.JSONDecodeError:
            # Fallback: extract the first JSON object present
            start, end = raw.find("{"), raw.rfind("}")
            if start != -1 and end != -1:
                return json.loads(raw[start : end + 1])
            raise
