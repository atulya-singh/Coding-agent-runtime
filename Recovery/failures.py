"""What went wrong, named, and whether doing it again could help.

Exceptions are matched by class name so this module never imports the SDK, then by
status code. Unknown failures are not retried.
"""
from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from typing import Optional


class FailureType(str, Enum):
    # plan.md Phase 6's taxonomy, verbatim.
    MODEL_TIMEOUT = "model_timeout"
    TOOL_TIMEOUT = "tool_timeout"
    COMMAND_FAILURE = "command_failure"
    TEST_FAILURE = "test_failure"
    SANDBOX_CRASH = "sandbox_crash"
    WORKER_CRASH = "worker_crash"
    NETWORK_FAILURE = "network_failure"
    RESOURCE_LIMIT = "resource_limit"
    AGENT_LOOP = "agent_loop"
    INVALID_TOOL_CALL = "invalid_tool_call"

    #: 429 and 529. RESOURCE_LIMIT is the sandbox's own CPU/memory/pid ceilings.
    RATE_LIMIT = "rate_limit"
    #: A 4xx that will fail every time, such as a bad key or a mistyped model id.
    INVALID_REQUEST = "invalid_request"
    #: Nothing recognised it. Never retried.
    UNKNOWN = "unknown"


@dataclass(frozen=True)
class Failure:
    """One classified failure. JSON-native, like everything else on the record."""

    type: FailureType
    retryable: bool
    exception: str = ""
    error: str = ""

    def to_dict(self) -> dict:
        return {
            "type": self.type.value,
            "retryable": self.retryable,
            "exception": self.exception,
            "error": self.error,
        }


#: Exception class name -> (what it was, whether to retry). A subclass counts as
#: its nearest listed ancestor.
_BY_NAME = {
    # -- the model call did not complete in time ----------------------------
    "APITimeoutError": (FailureType.MODEL_TIMEOUT, True),
    "DeadlineExceededError": (FailureType.MODEL_TIMEOUT, True),
    "ReadTimeout": (FailureType.MODEL_TIMEOUT, True),
    "PoolTimeout": (FailureType.MODEL_TIMEOUT, True),
    "TimeoutException": (FailureType.MODEL_TIMEOUT, True),
    "TimeoutError": (FailureType.MODEL_TIMEOUT, True),
    # -- it never got there, or never got back ------------------------------
    "APIConnectionError": (FailureType.NETWORK_FAILURE, True),
    "ConnectTimeout": (FailureType.NETWORK_FAILURE, True),
    "ConnectError": (FailureType.NETWORK_FAILURE, True),
    "RemoteProtocolError": (FailureType.NETWORK_FAILURE, True),
    "ConnectionError": (FailureType.NETWORK_FAILURE, True),
    # A response that did not parse. Usually transient, so worth another call.
    "APIResponseValidationError": (FailureType.NETWORK_FAILURE, True),
    # -- the provider said "not now" ----------------------------------------
    "RateLimitError": (FailureType.RATE_LIMIT, True),
    "OverloadedError": (FailureType.RATE_LIMIT, True),
    # The SDK's own marker for "this one is safe to repeat".
    "RetryableError": (FailureType.NETWORK_FAILURE, True),
    # -- the provider said no, and will say no again ------------------------
    "AuthenticationError": (FailureType.INVALID_REQUEST, False),
    "PermissionDeniedError": (FailureType.INVALID_REQUEST, False),
    "CredentialsError": (FailureType.INVALID_REQUEST, False),
    "BadRequestError": (FailureType.INVALID_REQUEST, False),
    "NotFoundError": (FailureType.INVALID_REQUEST, False),
    "UnprocessableEntityError": (FailureType.INVALID_REQUEST, False),
    "RequestTooLargeError": (FailureType.INVALID_REQUEST, False),
    # Sandbox-side, not retried here: the timeout already destroyed the container,
    # so Strategy C rebuilds it instead.
    "ToolTimeoutError": (FailureType.TOOL_TIMEOUT, False),
    "SandboxToolError": (FailureType.COMMAND_FAILURE, False),
}

#: Anything not in _BY_NAME and carrying an HTTP status gets classified by it,
#: so a provider error class this table has never seen is still handled.
_RETRY_STATUS = {429: FailureType.RATE_LIMIT, 529: FailureType.RATE_LIMIT}


def classify(exc: BaseException) -> Failure:
    """Name a failure and say whether repeating it could plausibly work."""
    error = str(exc) or repr(exc)
    name = type(exc).__name__

    # Nearest listed ancestor wins, so a timeout is not reported as the
    # connection error it inherits from.
    for klass in type(exc).__mro__:
        known = _BY_NAME.get(klass.__name__)
        if known is not None:
            failure_type, retryable = known
            return Failure(failure_type, retryable, name, error)

    status = getattr(exc, "status_code", None)
    if isinstance(status, int) and not isinstance(status, bool):
        if status in _RETRY_STATUS:
            return Failure(_RETRY_STATUS[status], True, name, error)
        if 500 <= status < 600:
            return Failure(FailureType.NETWORK_FAILURE, True, name, error)
        if 400 <= status < 500:
            return Failure(FailureType.INVALID_REQUEST, False, name, error)

    return Failure(FailureType.UNKNOWN, False, name, error)


def retry_after_seconds(exc: BaseException) -> Optional[float]:
    """The server's Retry-After in seconds, if it sent a numeric one."""
    response = getattr(exc, "response", None)
    headers = getattr(response, "headers", None)
    if headers is None:
        return None
    try:
        raw = headers.get("retry-after")
    except Exception:  # noqa: BLE001 -- a header bag that will not be read from
        return None
    if raw in (None, ""):
        return None
    try:
        seconds = float(raw)
    except (TypeError, ValueError):
        return None
    return seconds if seconds >= 0 else None
