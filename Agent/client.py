"""The model side of the loop. Runs on the host only, so the API key never reaches a container.

Responses become plain dicts here, and Recovery's retry policy is applied here.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, List, Optional

from Recovery.retry import RetryLog, RetryPolicy, retry_call
from Sandbox.secrets import SecretBroker

from .config import AgentConfig

API_KEY_NAME = "ANTHROPIC_API_KEY"


class ModelError(Exception):
    """The model call failed. An infrastructure failure, not an agent one."""


@dataclass
class ModelResponse:
    content: List[dict] = field(default_factory=list)
    stop_reason: str = ""
    usage: dict = field(default_factory=dict)
    #: Populated only when stop_reason is "refusal"; None otherwise.
    stop_details: Optional[dict] = None

    def tool_use_blocks(self) -> List[dict]:
        return [block for block in self.content if block.get("type") == "tool_use"]

    def text(self) -> str:
        return "\n".join(
            block.get("text", "") for block in self.content if block.get("type") == "text"
        )


def _as_dict(block: Any) -> dict:
    if isinstance(block, dict):
        return block
    # SDK content blocks are pydantic models.
    return block.model_dump()


def _usage_dict(usage: Any) -> dict:
    if usage is None:
        return {}
    raw = usage if isinstance(usage, dict) else usage.model_dump()
    return {
        "input_tokens": raw.get("input_tokens", 0) or 0,
        "output_tokens": raw.get("output_tokens", 0) or 0,
        "cache_creation_input_tokens": raw.get("cache_creation_input_tokens", 0) or 0,
        "cache_read_input_tokens": raw.get("cache_read_input_tokens", 0) or 0,
    }


def _stop_details(details: Any) -> Optional[dict]:
    """Only present on a refusal, and null for every other stop reason."""
    if details is None:
        return None
    return details if isinstance(details, dict) else details.model_dump()


class ModelClient:
    """Wraps the Messages API for one run. `client` is injectable for tests."""

    @staticmethod
    def _resolve_key(api_key: Optional[str], broker: Optional[SecretBroker]) -> Optional[str]:
        """The broker's key, or None to let the SDK try its own credential sources."""
        if api_key is not None:
            return api_key
        try:
            return (broker or SecretBroker()).get_secret(API_KEY_NAME)
        except KeyError:
            return None

    def __init__(
        self,
        config: Optional[AgentConfig] = None,
        api_key: Optional[str] = None,
        client: Any = None,
        broker: Optional[SecretBroker] = None,
        retry_policy: Optional[RetryPolicy] = None,
    ):
        self.config = config or AgentConfig()
        self.retry_policy = retry_policy or self.config.retry
        #: Every retry this client made, in order. Empty if there were none.
        self.retry_log = RetryLog()
        if client is not None:
            self._client = client
        else:
            import anthropic  # imported lazily: the scripted path needs no SDK

            self._client = anthropic.Anthropic(
                api_key=self._resolve_key(api_key, broker),
                timeout=self.config.request_timeout,
                # Off, so the SDK's own retries do not nest inside ours and go uncounted.
                max_retries=0,
            )

    def request_kwargs(self, messages: List[dict], tools: List[dict], system: str) -> dict:
        """Everything sent to the API, as one dict -- so the request that produced
        a result can be inspected and recorded rather than reconstructed."""
        kwargs = {
            "model": self.config.model,
            "max_tokens": self.config.max_tokens,
            "system": system,
            "tools": tools,
            "messages": messages,
        }
        # Adaptive is the only on-mode the current models accept; the older
        # fixed `budget_tokens` form is rejected by them.
        tunable = self.config.takes_adaptive_and_effort
        if tunable and self.config.thinking == "adaptive":
            kwargs["thinking"] = {"type": "adaptive"}
        if tunable and self.config.effort:
            kwargs["output_config"] = {"effort": self.config.effort}
        return kwargs

    def preflight(self) -> int:
        """Check the credentials and model id with a free call, before building a container."""
        response = self._call(
            "messages.count_tokens",
            lambda: self._client.messages.count_tokens(
                model=self.config.model,
                messages=[{"role": "user", "content": "ping"}],
            ),
        )
        return getattr(response, "input_tokens", 0)

    def _call(self, operation: str, func) -> Any:
        """One API call, retried per the policy, with failures raised as ModelError."""
        spent_before = len(self.retry_log)
        try:
            return retry_call(
                operation, func, policy=self.retry_policy, on_retry=self.retry_log
            )
        except Exception as exc:
            # Keep the class name, so a rate limit can be told from a bad request.
            spent = len(self.retry_log) - spent_before
            suffix = f" (after {spent} retr{'y' if spent == 1 else 'ies'})" if spent else ""
            raise ModelError(f"{type(exc).__name__}: {exc}{suffix}") from exc

    def generate(self, messages: List[dict], tools: List[dict], system: str) -> ModelResponse:
        response = self._call(
            "messages.create",
            lambda: self._client.messages.create(**self.request_kwargs(messages, tools, system)),
        )
        return ModelResponse(
            content=[_as_dict(block) for block in response.content],
            stop_reason=getattr(response, "stop_reason", "") or "",
            usage=_usage_dict(getattr(response, "usage", None)),
            stop_details=_stop_details(getattr(response, "stop_details", None)),
        )
