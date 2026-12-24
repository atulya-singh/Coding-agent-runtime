"""Prove the retry policy before it is trusted with a real run.

    python -m Recovery.selftest

No Docker, no network, no API key -- and no waiting, because `retry_call` takes
its `sleep` as an argument and every check here passes a counter instead. That
is deliberate: the interesting cases are the slow ones (five retries, 31
seconds of backoff, a server-sent Retry-After), and a suite that had to live
through them in real time would not be run often enough to be worth having.

`--offline` is accepted and ignored, so this matches how the other packages are
invoked; there is no online half to skip.

The one import outside this package is the shared `Checks` helper. Recovery is
a leaf at runtime -- nothing in the package proper imports Agent, State,
Evaluation or Sandbox -- and the checks below deliberately reach into Agent to
confirm the wiring at the call site actually took.
"""
from __future__ import annotations

import argparse
import logging
import random
import sys
from typing import List, Optional

from Evaluation.selftest import Checks
from Execution.tools.base import ToolTimeoutError

from .context import (
    HARNESS_PREFIX,
    ContextAdvisor,
    ContextPolicy,
    call_failed,
    describe_parameters,
    validate_context_policy,
    validate_tool_call,
)
from .escalation import (
    EscalationPolicy,
    next_model,
    summarize_attempt,
    validate_escalation_policy,
)
from .failures import FailureType, classify, retry_after_seconds
from .repair import RepairPolicy, RepairStep, repair_note, validate_repair_policy
from .restart import OPENINGS, RestartPolicy, restart_summary, validate_restart_policy
from .retry import (
    MAX_RETRY_AFTER,
    MIN_JITTER,
    RetryAttempt,
    RetryLog,
    RetryPolicy,
    retry_call,
    validate_policy,
)
from .rollback import with_note

#: Exception names the table claims come from the anthropic SDK. Checked against
#: the installed SDK below, because a renamed exception class would silently
#: stop being retried and nothing else would notice.
SDK_EXCEPTIONS = [
    "APITimeoutError",
    "APIConnectionError",
    "APIResponseValidationError",
    "RateLimitError",
    "OverloadedError",
    "AuthenticationError",
    "PermissionDeniedError",
    "BadRequestError",
    "NotFoundError",
    "UnprocessableEntityError",
    "RequestTooLargeError",
    "DeadlineExceededError",
    "CredentialsError",
    "RetryableError",
]


# ---- doubles ---------------------------------------------------------------


class Sleeper:
    """Records what it was asked to wait for instead of waiting for it."""

    def __init__(self) -> None:
        self.delays: List[float] = []

    def __call__(self, seconds: float) -> None:
        self.delays.append(seconds)

    @property
    def total(self) -> float:
        return sum(self.delays)


class Flaky:
    """Raises the queued exceptions in order, then returns a value."""

    def __init__(self, failures: List[BaseException], value: str = "ok"):
        self.failures = list(failures)
        self.value = value
        self.calls = 0

    def __call__(self):
        self.calls += 1
        if self.failures:
            raise self.failures.pop(0)
        return self.value


class Headers:
    def __init__(self, values: Optional[dict] = None):
        self.values = values or {}

    def get(self, key, default=None):
        return self.values.get(key, default)


class FakeResponse:
    def __init__(self, headers: Optional[dict] = None):
        self.headers = Headers(headers)


# Named to match the SDK's classes, since classification is by name. Real
# instances of the SDK's own exceptions need an httpx request to construct;
# the name check further down is what ties these stand-ins to the real ones.
class APITimeoutError(Exception):
    pass


class APIConnectionError(Exception):
    pass


class RateLimitError(Exception):
    status_code = 429

    def __init__(self, message="rate limited", retry_after=None):
        super().__init__(message)
        self.response = FakeResponse({"retry-after": retry_after} if retry_after else {})


class AuthenticationError(Exception):
    status_code = 401


class OverloadedError(Exception):
    status_code = 529


class InternalServerError(Exception):
    status_code = 500


class WeirdProviderError(Exception):
    """A class the table has never heard of, carrying only a status code."""

    def __init__(self, status_code: int):
        super().__init__(f"HTTP {status_code}")
        self.status_code = status_code


class SubclassedTimeout(APITimeoutError):
    """Classification must walk the MRO, not just look at the leaf class."""


# ---- the policy itself -----------------------------------------------------


def check_policy(c: Checks) -> None:
    print("\n--- the backoff schedule")
    policy = RetryPolicy()

    c.equal("five retries by default", policy.max_retries, 5)
    c.equal("which is six attempts", policy.max_attempts, 6)
    c.equal("the waits double", policy.schedule(), [1.0, 2.0, 4.0, 8.0, 16.0])
    c.equal("31 seconds of patience in total", policy.worst_case_wait(), 31.0)

    capped = RetryPolicy(base_delay=10.0, multiplier=10.0, max_delay=30.0, max_retries=4)
    c.equal("no single wait exceeds max_delay", capped.schedule(), [10.0, 30.0, 30.0, 30.0])

    c.raises("backoff() rejects a 0th retry", ValueError, lambda: policy.backoff(0))

    zero = RetryPolicy(max_retries=0)
    c.equal("max_retries 0 means one attempt and no waits", zero.schedule(), [])

    print("\n--- jitter")
    jittered = RetryPolicy(jitter=True)
    rng = random.Random(1234)
    draws = [jittered.delay_for(3, rng=rng) for _ in range(200)]
    c.check(
        "jitter stays inside [0.5x, 1.0x] of the computed wait",
        all(4.0 * MIN_JITTER <= draw <= 4.0 for draw in draws),
        f"min {min(draws):.3f}, max {max(draws):.3f}, expected within [2.0, 4.0]",
    )
    c.check("jitter actually varies", len(set(draws)) > 100, f"{len(set(draws))} distinct values")
    c.check(
        "even a jittered wait grows with the retry number",
        jittered.delay_for(1, rng=random.Random(7)) < jittered.delay_for(5, rng=random.Random(7)),
    )
    c.equal("jitter off gives the bare exponential", RetryPolicy(jitter=False).delay_for(4), 8.0)

    print("\n--- policy as configuration")
    custom = RetryPolicy(max_retries=3, base_delay=0.5, multiplier=3.0, max_delay=9.0, jitter=False)
    c.equal("roundtrips through a dict", RetryPolicy.from_dict(custom.to_dict()), custom)
    c.equal("an absent block is the defaults", RetryPolicy.from_dict(None), RetryPolicy())
    c.equal("a partial block fills in the rest", RetryPolicy.from_dict({"max_retries": 2}).base_delay, 1.0)

    c.equal("a valid policy has no complaints", validate_policy(RetryPolicy()), [])
    c.check("negative retries are rejected", validate_policy(RetryPolicy(max_retries=-1)))
    c.check("a zero base delay is rejected", validate_policy(RetryPolicy(base_delay=0)))
    c.check("a shrinking multiplier is rejected", validate_policy(RetryPolicy(multiplier=0.5)))
    c.check(
        "a cap below the base delay is rejected",
        validate_policy(RetryPolicy(base_delay=10.0, max_delay=1.0)),
    )


# ---- what counts as worth repeating ---------------------------------------


def check_classification(c: Checks) -> None:
    print("\n--- classifying failures")

    cases = [
        (APITimeoutError("took too long"), FailureType.MODEL_TIMEOUT, True),
        (APIConnectionError("connection reset"), FailureType.NETWORK_FAILURE, True),
        (ConnectionError("dns died"), FailureType.NETWORK_FAILURE, True),
        (TimeoutError("socket timeout"), FailureType.MODEL_TIMEOUT, True),
        (RateLimitError(), FailureType.RATE_LIMIT, True),
        (OverloadedError("529"), FailureType.RATE_LIMIT, True),
        (InternalServerError("500"), FailureType.NETWORK_FAILURE, True),
        (AuthenticationError("bad key"), FailureType.INVALID_REQUEST, False),
    ]
    for exc, expected_type, expected_retryable in cases:
        failure = classify(exc)
        c.equal(f"{type(exc).__name__} -> {expected_type.value}", failure.type, expected_type)
        c.equal(f"  ...and is {'retried' if expected_retryable else 'not retried'}",
                failure.retryable, expected_retryable)

    c.equal(
        "an unknown class is classified by its status code (503)",
        classify(WeirdProviderError(503)).type,
        FailureType.NETWORK_FAILURE,
    )
    c.check("  ...and retried", classify(WeirdProviderError(503)).retryable)
    c.equal(
        "an unknown 404 is classified as an invalid request",
        classify(WeirdProviderError(404)).type,
        FailureType.INVALID_REQUEST,
    )
    c.check("  ...and not retried", not classify(WeirdProviderError(404)).retryable)
    c.equal(
        "an unknown 429 is still a rate limit",
        classify(WeirdProviderError(429)).type,
        FailureType.RATE_LIMIT,
    )

    c.equal(
        "classification walks the MRO to the nearest known ancestor",
        classify(SubclassedTimeout("derived")).type,
        FailureType.MODEL_TIMEOUT,
    )

    unknown = classify(ValueError("a bug, not a blip"))
    c.equal("an unrecognised exception is UNKNOWN", unknown.type, FailureType.UNKNOWN)
    c.check("  ...and is never retried", not unknown.retryable)

    failure = classify(RuntimeError("boom"))
    c.equal("the class name is kept for the record", failure.exception, "RuntimeError")
    c.equal("so is the message", failure.error, "boom")
    c.check("and it serialises", isinstance(failure.to_dict()["retryable"], bool))

    print("\n--- sandbox failures are recorded, not retried here")
    # The decision this encodes: Sandbox._run destroys the container when a
    # command times out, so there is nothing left to call again. Recovering
    # from one means rebuilding from a checkpoint, which is a run-level
    # operation and not part of this slice.
    tool = classify(ToolTimeoutError("pytest timed out after 600s"))
    c.equal("a real ToolTimeoutError is named as one", tool.type, FailureType.TOOL_TIMEOUT)
    c.check("  ...and is not retried in place", not tool.retryable)


def check_retry_after(c: Checks) -> None:
    print("\n--- Retry-After")
    c.equal("read from the response headers", retry_after_seconds(RateLimitError(retry_after="7")), 7.0)
    c.equal("absent when the server sent none", retry_after_seconds(RateLimitError()), None)
    c.equal("absent on an exception with no response", retry_after_seconds(ValueError("x")), None)
    c.equal(
        "an HTTP-date is ignored rather than guessed at",
        retry_after_seconds(RateLimitError(retry_after="Wed, 21 Oct 2026 07:28:00 GMT")),
        None,
    )
    c.equal("a negative value is ignored", retry_after_seconds(RateLimitError(retry_after="-5")), None)

    policy = RetryPolicy(jitter=False)
    c.equal("it overrides the computed wait", policy.delay_for(1, retry_after=12.0), 12.0)
    c.equal(
        "and is capped, so a run cannot be parked for an hour",
        policy.delay_for(1, retry_after=9999.0),
        MAX_RETRY_AFTER,
    )
    c.equal(
        "ignored entirely when the policy says so",
        RetryPolicy(jitter=False, respect_retry_after=False).delay_for(2, retry_after=99.0),
        2.0,
    )


# ---- retry_call ------------------------------------------------------------


def check_retry_call(c: Checks) -> None:
    print("\n--- retry_call")
    policy = RetryPolicy(jitter=False)

    sleeper, log = Sleeper(), RetryLog()
    func = Flaky([])
    c.equal(
        "a call that works is called once",
        retry_call("op", func, policy, on_retry=log, sleep=sleeper),
        "ok",
    )
    c.equal("  ...with no retries", len(log), 0)
    c.equal("  ...and no waiting", sleeper.delays, [])

    sleeper, log = Sleeper(), RetryLog()
    func = Flaky([APITimeoutError("1"), APIConnectionError("2")])
    c.equal(
        "two transient failures then success returns the value",
        retry_call("op", func, policy, on_retry=log, sleep=sleeper),
        "ok",
    )
    c.equal("  ...after three attempts", func.calls, 3)
    c.equal("  ...with two retries recorded", len(log), 2)
    c.equal("  ...waiting 1s then 2s", sleeper.delays, [1.0, 2.0])
    c.equal(
        "  ...each named by what went wrong",
        [attempt.failure for attempt in log],
        [FailureType.MODEL_TIMEOUT.value, FailureType.NETWORK_FAILURE.value],
    )
    c.equal("  ...numbered from one", [attempt.retry for attempt in log], [1, 2])

    print("\n--- giving up")
    sleeper, log = Sleeper(), RetryLog()
    func = Flaky([APITimeoutError(f"attempt {i}") for i in range(20)])
    c.raises(
        "an operation that never recovers raises the original exception",
        APITimeoutError,
        lambda: retry_call("op", func, policy, on_retry=log, sleep=sleeper),
    )
    c.equal("  ...after exactly six attempts", func.calls, 6)
    c.equal("  ...having retried exactly five times", len(log), 5)
    c.equal("  ...with the full schedule", sleeper.delays, [1.0, 2.0, 4.0, 8.0, 16.0])
    c.equal("  ...and 31 seconds of waiting, never more", sleeper.total, 31.0)
    c.check(
        "  ...with no sleep after the final failure",
        len(sleeper.delays) == policy.max_retries,
        f"slept {len(sleeper.delays)} times for {policy.max_retries} retries",
    )

    print("\n--- failures that repeating cannot fix")
    sleeper, log = Sleeper(), RetryLog()
    func = Flaky([AuthenticationError("bad key")])
    c.raises(
        "a bad key fails immediately",
        AuthenticationError,
        lambda: retry_call("op", func, policy, on_retry=log, sleep=sleeper),
    )
    c.equal("  ...on the first attempt", func.calls, 1)
    c.equal("  ...with nothing retried", len(log), 0)
    c.equal("  ...and nothing waited", sleeper.delays, [])

    sleeper = Sleeper()
    func = Flaky([KeyboardInterrupt()])
    c.raises(
        "an interrupt is honoured rather than slept on",
        KeyboardInterrupt,
        lambda: retry_call("op", func, policy, sleep=sleeper),
    )
    c.equal("  ...immediately", sleeper.delays, [])

    print("\n--- a rate limit with a Retry-After")
    sleeper, log = Sleeper(), RetryLog()
    func = Flaky([RateLimitError(retry_after="4.5")])
    retry_call("op", func, policy, on_retry=log, sleep=sleeper)
    c.equal("the server's wait is used", sleeper.delays, [4.5])
    c.check("and flagged as the server's, not ours", log.attempts[0].from_retry_after)

    sleeper, log = Sleeper(), RetryLog()
    retry_call("op", Flaky([APITimeoutError("x")]), policy, on_retry=log, sleep=sleeper)
    c.check("our own backoff is not flagged that way", not log.attempts[0].from_retry_after)


def check_retry_log(c: Checks) -> None:
    print("\n--- the retry log")
    log = RetryLog()
    c.check("an empty log is falsey", not log)
    c.equal("and reports nothing", log.summary_line(), "no retries")
    c.equal("and serialises to an empty list", log.to_dicts(), [])

    for failure in ("model_timeout", "model_timeout", "rate_limit"):
        log(RetryAttempt(operation="messages.create", retry=1, failure=failure, error="e", delay_s=2.0))

    c.equal("counts by failure type", log.counts_by_failure(), {"model_timeout": 2, "rate_limit": 1})
    c.check("summarises in one line", "3 retries" in log.summary_line(), log.summary_line())
    c.check("reports what it waited", "6.0s" in log.summary_line(), log.summary_line())

    record = log.to_dicts()[0]
    c.equal("every attempt carries its operation", record["operation"], "messages.create")
    c.check("and when it happened", bool(record["at"]))
    c.check(
        "records are JSON-native",
        all(isinstance(value, (str, int, float, bool)) for value in record.values()),
        str(record),
    )

    long_error = RetryAttempt("op", 1, "unknown", "x" * 5000, 1.0).to_dict()["error"]
    c.check("a huge error message is truncated", len(long_error) == 500, f"{len(long_error)} chars")


# ---- the call site ---------------------------------------------------------


class FakeMessage:
    content: list = []
    stop_reason = "end_turn"
    usage = None
    stop_details = None


class FakeCount:
    input_tokens = 7


class FakeSDK:
    """The two methods ModelClient calls, and nothing else."""

    def __init__(self, create_failures=None, count_failures=None):
        failing_create = Flaky(list(create_failures or []), value=FakeMessage())
        failing_count = Flaky(list(count_failures or []), value=FakeCount())

        class Messages:
            @staticmethod
            def create(**_kwargs):
                return failing_create()

            @staticmethod
            def count_tokens(**_kwargs):
                return failing_count()

        self.messages = Messages()
        self.create_calls = failing_create
        self.count_calls = failing_count


def check_model_client(c: Checks) -> None:
    """Retry is only worth anything if it is actually wired into the call."""
    print("\n--- ModelClient")
    from Agent.client import ModelClient, ModelError
    from Agent.config import AgentConfig

    # Real sleeps, but microscopic ones: this exercises the production path
    # (ModelClient does not expose a sleep seam) without costing 31 seconds.
    fast = RetryPolicy(base_delay=0.001, multiplier=2.0, max_delay=0.01, jitter=False)
    config = AgentConfig(retry=fast)

    sdk = FakeSDK(create_failures=[APITimeoutError("slow"), RateLimitError()])
    client = ModelClient(config, client=sdk)
    response = client.generate([{"role": "user", "content": "hi"}], [], "sys")
    c.check("generate survives a timeout and a rate limit", response is not None)
    c.equal("  ...taking three attempts", sdk.create_calls.calls, 3)
    c.equal("  ...and recording both retries", len(client.retry_log), 2)
    c.equal(
        "  ...labelled with the operation that failed",
        {attempt.operation for attempt in client.retry_log},
        {"messages.create"},
    )

    sdk = FakeSDK(create_failures=[APITimeoutError("x")] * 20)
    client = ModelClient(config, client=sdk)
    c.raises(
        "an unrecoverable turn still ends as ModelError",
        ModelError,
        lambda: client.generate([], [], ""),
    )
    c.equal("  ...after six attempts", sdk.create_calls.calls, 6)
    c.equal("  ...with five retries on the record", len(client.retry_log), 5)

    sdk = FakeSDK(create_failures=[AuthenticationError("bad key")])
    client = ModelClient(config, client=sdk)
    c.raises("a bad key is not retried", ModelError, lambda: client.generate([], [], ""))
    c.equal("  ...costing one attempt", sdk.create_calls.calls, 1)
    c.equal("  ...and no retries", len(client.retry_log), 0)

    sdk = FakeSDK(count_failures=[APIConnectionError("flaky wifi")])
    client = ModelClient(config, client=sdk)
    c.equal("preflight retries too", client.preflight(), 7)
    c.equal("  ...and says so", len(client.retry_log), 1)

    c.equal(
        "a fresh client starts with an empty log, not a missing one",
        ModelClient(config, client=FakeSDK()).retry_log.to_dicts(),
        [],
    )

    print("\n--- one retry layer, not two")
    try:
        import anthropic
    except ImportError:
        print("  SKIP  the anthropic SDK is not installed")
        return

    seen: dict = {}

    class Recorder:
        def __init__(self, **kwargs):
            seen.update(kwargs)

    original = anthropic.Anthropic
    anthropic.Anthropic = Recorder
    try:
        # Never sent anywhere: Recorder makes no request. The broker is
        # bypassed so this does not touch a real credential.
        ModelClient(AgentConfig(), api_key="not-a-real-key")
    finally:
        anthropic.Anthropic = original

    c.equal(
        "the SDK's own retries are disabled so counts stay honest",
        seen.get("max_retries"),
        0,
    )

    missing = [name for name in SDK_EXCEPTIONS if not hasattr(anthropic, name)]
    c.check(
        "every SDK exception the table names still exists",
        not missing,
        f"gone from anthropic {anthropic.__version__}: {', '.join(missing)}",
    )


# ---- Strategy B: retry with context ----------------------------------------


SPECS = [
    {
        "name": "read_file",
        "input_schema": {
            "type": "object",
            "properties": {"path": {"type": "string"}},
            "required": ["path"],
        },
    },
    {
        "name": "write_file",
        "input_schema": {
            "type": "object",
            "properties": {"path": {"type": "string"}, "content": {"type": "string"}},
            "required": ["path", "content"],
        },
    },
    {
        "name": "search_code",
        "input_schema": {
            "type": "object",
            "properties": {
                "query": {"type": "string"},
                "max_results": {"type": "integer"},
                "case_sensitive": {"type": "boolean"},
            },
            "required": ["query"],
        },
    },
    # A spec that documents no properties, the way a minimal tool definition
    # does. Nothing may be rejected against it.
    {"name": "git_diff", "input_schema": {"type": "object"}},
]


class FakeResult:
    """The four fields the advisor reads off a ToolResult."""

    def __init__(self, success=True, output="out", error=None, metadata=None):
        self.success = success
        self.output = output
        self.error = error
        self.metadata = metadata or {}


def check_tool_call_validation(c: Checks) -> None:
    print("\n--- invalid tool calls")

    c.equal("a good call passes", validate_tool_call("read_file", {"path": "a.py"}, SPECS), "")
    c.equal(
        "so does an optional argument",
        validate_tool_call("search_code", {"query": "x", "max_results": 10}, SPECS),
        "",
    )
    c.equal(
        "a spec with no documented properties rejects nothing",
        validate_tool_call("git_diff", {"anything": 1, "at": "all"}, SPECS),
        "",
    )

    unknown = validate_tool_call("reed_file", {"path": "a.py"}, SPECS)
    c.check("an unknown tool is named as such", "no tool called" in unknown, unknown)
    c.check("with the nearest real one suggested", "read_file" in unknown, unknown)
    c.check("and the full list", "write_file" in unknown and "git_diff" in unknown, unknown)

    missing = validate_tool_call("write_file", {"path": "a.py"}, SPECS)
    c.check("a missing required argument is named", "content" in missing, missing)
    c.check("with the signature quoted back", "required" in missing, missing)

    typo = validate_tool_call("read_file", {"pth": "a.py"}, SPECS)
    c.check("an unknown argument is named", "pth" in typo, typo)
    c.check("with the nearest real one suggested", "pth -> path" in typo, typo)
    c.check("and the missing required one too", "missing required" in typo, typo)

    wrong = validate_tool_call("search_code", {"query": "x", "max_results": "ten"}, SPECS)
    c.check("a wrong type is named", "max_results must be a integer" in wrong, wrong)
    c.equal(
        "a boolean is not accepted as a number",
        "max_results must be a integer, got a boolean"
        in validate_tool_call("search_code", {"query": "x", "max_results": True}, SPECS),
        True,
    )
    c.equal(
        "but a real boolean field takes one",
        validate_tool_call("search_code", {"query": "x", "case_sensitive": True}, SPECS),
        "",
    )
    c.check(
        "arguments that are not an object at all are rejected",
        "takes an object" in validate_tool_call("read_file", "a.py", SPECS),
    )

    c.check(
        "a tool's signature reads like a signature",
        describe_parameters(SPECS[1]) == "expected path (string, required), content (string, required)",
        describe_parameters(SPECS[1]),
    )

    print("\n--- rejection happens before dispatch")
    advisor = ContextAdvisor(ContextPolicy(), SPECS)
    rejected = advisor.check_call("write_file", {"path": "a.py"})
    c.check("a bad call is refused", rejected is not None)
    c.equal("named as an invalid tool call", rejected.failure, FailureType.INVALID_TOOL_CALL.value)
    c.check("and marked as coming from the harness", rejected.message.startswith(HARNESS_PREFIX))
    c.equal("a good call is not", advisor.check_call("read_file", {"path": "a.py"}), None)
    c.equal(
        "schema checks can be switched off",
        ContextAdvisor(ContextPolicy(validate_tool_calls=False), SPECS).check_call("nope", {}),
        None,
    )
    c.equal(
        "and are skipped when there are no specs to check against",
        ContextAdvisor(ContextPolicy(), []).check_call("nope", {}),
        None,
    )


def check_loop_detection(c: Checks) -> None:
    print("\n--- loops")
    policy = ContextPolicy(repeat_threshold=3, max_nudges=2)
    advisor = ContextAdvisor(policy, SPECS)

    failing = FakeResult(success=False, error="old_string not found in a.py")
    said = [advisor.observe("edit_file", {"path": "a.py"}, failing) for _ in range(5)]

    c.equal("the first two identical failures pass without comment", said[:2], [None, None])
    c.check("the third is called out", said[2] is not None)
    c.equal("as a loop", said[2].failure, FailureType.AGENT_LOOP.value)
    c.equal("counting the repeats", said[2].occurrences, 3)
    c.check("the fourth is called out again", said[3] is not None and not said[3].escalate)
    c.check("the fifth escalates", said[4] is not None and said[4].escalate)
    c.check("and the advisor says so once", advisor.escalated is said[4])
    c.check("the message says why the run is stopping", "being stopped" in said[4].message)
    c.equal("every one is on the record", len(advisor.interventions), 3)

    print("\n--- what is not a loop")
    advisor = ContextAdvisor(policy, SPECS)
    # The honest cycle: the same command, a different result each time. This is
    # how the job gets done and must never be flagged.
    for attempt in range(6):
        said = advisor.observe("run_tests", {"command": "pytest -q"}, FakeResult(output=f"run {attempt}"))
        if said is not None:
            break
    c.equal("the same command with changing output is never flagged", advisor.interventions, [])

    advisor = ContextAdvisor(policy, SPECS)
    for path in ("a.py", "b.py", "c.py", "d.py", "e.py"):
        advisor.observe("read_file", {"path": path}, FakeResult(output=path))
    c.equal("different arguments are never a repeat", advisor.interventions, [])

    print("\n--- repeating something harmless")
    advisor = ContextAdvisor(policy, SPECS)
    said = [advisor.observe("read_file", {"path": "a.py"}, FakeResult(output="same")) for _ in range(6)]
    c.check("re-reading the same file is mentioned", said[2] is not None)
    c.check("  ...but never escalates: it is wasteful, not broken", advisor.escalated is None)
    c.equal(
        "  ...and is not repeated forever",
        len([entry for entry in said if entry is not None]),
        policy.max_nudges,
    )

    print("\n--- a command that keeps failing")
    advisor = ContextAdvisor(ContextPolicy(failure_threshold=3, max_nudges=2), SPECS)
    # Different arguments every time, the identical complaint back: the repeat
    # rule cannot see this one, which is what the second detector is for.
    said = [
        advisor.observe("edit_file", {"old_string": f"v{i}"}, FakeResult(success=False, error="no match"))
        for i in range(3)
    ]
    c.check("the same error under different arguments is caught", said[2] is not None)
    c.equal("as a command failure", said[2].failure, FailureType.COMMAND_FAILURE.value)
    c.check("naming the shared assumption", "assumption" in said[2].message, said[2].message)

    print("\n--- a nonzero exit is a failure even when the tool worked")
    ran = FakeResult(success=True, output={"exit_code": 1, "stdout": "", "stderr": "boom"})
    c.check("a failing command counts as a failure", call_failed(ran))
    c.check("a passing one does not", not call_failed(FakeResult(output={"exit_code": 0})))
    c.check("nor does a plain successful tool", not call_failed(FakeResult()))
    c.check("metadata carries it too", call_failed(FakeResult(metadata={"exit_code": 2})))

    advisor = ContextAdvisor(policy, SPECS)
    said = [advisor.observe("run_command", {"command": "make"}, ran) for _ in range(5)]
    c.check("an identically failing command is a loop", said[2] is not None)
    c.check("  ...and does escalate, unlike a harmless repeat", said[4].escalate)

    print("\n--- the window")
    narrow = ContextAdvisor(ContextPolicy(repeat_threshold=3, window=3), SPECS)
    same = FakeResult(output="x")
    narrow.observe("read_file", {"path": "a.py"}, same)
    for path in ("b.py", "c.py", "d.py"):
        narrow.observe("read_file", {"path": path}, FakeResult(output=path))
    narrow.observe("read_file", {"path": "a.py"}, same)
    narrow.observe("read_file", {"path": "a.py"}, same)
    c.equal("repeats spread beyond the window are not a loop", narrow.interventions, [])

    print("\n--- the control arm")
    off = ContextAdvisor(ContextPolicy(enabled=False), SPECS)
    for _ in range(10):
        off.observe("edit_file", {"path": "a.py"}, failing)
    c.equal("a disabled advisor says nothing", off.interventions, [])
    c.equal("and never ends a run", off.escalated, None)
    c.equal("nor rejects a call", off.check_call("nope", {}), None)
    c.equal("but still watches", len(off.history), 10)


def check_context_policy(c: Checks) -> None:
    print("\n--- the context policy")
    policy = ContextPolicy()
    c.equal("roundtrips through a dict", ContextPolicy.from_dict(policy.to_dict()), policy)
    c.equal("an absent block is the defaults", ContextPolicy.from_dict(None), ContextPolicy())
    c.equal("a valid policy has no complaints", validate_context_policy(policy), [])
    c.check(
        "a threshold of 1 is rejected: the first call would be its own repeat",
        validate_context_policy(ContextPolicy(repeat_threshold=1)),
    )
    c.check(
        "a window smaller than the threshold is rejected",
        validate_context_policy(ContextPolicy(repeat_threshold=5, window=3)),
    )
    c.check("negative nudges are rejected", validate_context_policy(ContextPolicy(max_nudges=-1)))

    advisor = ContextAdvisor(ContextPolicy(repeat_threshold=2, max_nudges=0), SPECS)
    failing = FakeResult(success=False, error="nope")
    advisor.observe("edit_file", {}, failing)
    said = advisor.observe("edit_file", {}, failing)
    c.check("max_nudges 0 ends the run on the first repeat", said.escalate)

    advisor = ContextAdvisor(ContextPolicy(), SPECS)
    c.equal("an advisor with nothing to say says so", advisor.summary_line(), "no interventions")
    advisor.observe("edit_file", {}, FakeResult(success=False, error="x"))
    advisor.observe("edit_file", {}, FakeResult(success=False, error="x"))
    advisor.observe("edit_file", {}, FakeResult(success=False, error="x"))
    c.check("and summarises when it does", "repeated_call" in advisor.summary_line())

    record = advisor.interventions[0]
    c.check(
        "interventions are JSON-native",
        all(isinstance(value, (str, int, float, bool)) for value in record.values()),
        str(record),
    )


def check_escalation_policy(c: Checks) -> None:
    print("\n--- strategy D: the ladder and the handoff summary")
    ladder = ["a", "b", "c"]
    c.equal("the next model is one step up", next_model(ladder, "a"), "b")
    c.equal("the top has nowhere to go", next_model(ladder, "c"), None)
    c.equal("an unknown model is not guessed at", next_model(ladder, "z"), None)

    c.equal("the default policy is valid", validate_escalation_policy(EscalationPolicy()), [])
    c.check("a repeated model is rejected", bool(validate_escalation_policy(EscalationPolicy(ladder=["a", "a"]))))
    c.check("so is a ladder of one", bool(validate_escalation_policy(EscalationPolicy(ladder=["a"]))))
    c.equal(
        "unless escalation is off",
        validate_escalation_policy(EscalationPolicy(enabled=False, ladder=["a"])),
        [],
    )
    policy = EscalationPolicy(enabled=False, ladder=ladder)
    c.equal("it roundtrips", EscalationPolicy.from_dict(policy.to_dict()), policy)

    calls = [
        {"tool": "edit_file", "arguments": {"path": "kept.py"}, "success": True},
        {"tool": "edit_file", "arguments": {"path": "failed.py"}, "success": False, "error": "no match"},
        {"tool": "write_file", "arguments": {"path": "refused.py"}, "success": False,
         "error": "bad call", "dispatched": False},
        {"tool": "run_tests", "arguments": {}, "success": False, "error": "E" * 5000},
    ]
    summary = summarize_attempt(calls, [{"reason": "repeated_call"}])
    c.check("the summary names files that changed", "kept.py" in summary)
    c.check("and not edits that never happened", "failed.py" not in summary and "refused.py" not in summary)
    c.check("it says what the agent was warned about", "repeated_call" in summary)
    c.check("one huge error does not take it over", len(summary) < 1000, str(len(summary)))
    c.equal("the same run gives the same summary", summarize_attempt(calls, [{"reason": "repeated_call"}]), summary)
    c.check("an attempt with no calls still has one", bool(summarize_attempt([], [])))


def check_agent_config(c: Checks) -> None:
    print("\n--- the policy as agent configuration")
    from pathlib import Path

    from Agent.config import AgentConfig, load_config, validate_config

    config = AgentConfig()
    c.equal("an agent has a retry policy by default", config.retry, RetryPolicy())
    c.equal(
        "it roundtrips with the rest of the config",
        AgentConfig.from_dict(config.to_dict()).retry,
        config.retry,
    )
    c.equal(
        "a bad policy is reported through the config's own errors",
        validate_config(AgentConfig(retry=RetryPolicy(max_retries=-2))),
        ["retry: max_retries must be zero or more, got -2"],
    )

    c.equal("an agent has a context policy too", config.context, ContextPolicy())
    c.equal(
        "which also roundtrips",
        AgentConfig.from_dict(config.to_dict()).context,
        config.context,
    )
    c.equal(
        "and is validated through the same errors",
        validate_config(AgentConfig(context=ContextPolicy(max_nudges=-1))),
        ["context: max_nudges must be zero or more, got -1"],
    )

    shipped = Path(__file__).parent.parent / "Agent" / "config.yaml"
    if shipped.exists():
        loaded = load_config(shipped)
        policy = loaded.retry
        c.equal("the shipped config asks for five retries", policy.max_retries, 5)
        c.equal("  ...with the doubling schedule", policy.schedule(), [1.0, 2.0, 4.0, 8.0, 16.0])
        c.equal("  ...and no complaints", validate_policy(policy), [])
        c.check("  ...and turns Strategy B on", loaded.context.enabled)
        c.equal("  ...with no complaints either", validate_context_policy(loaded.context), [])


def check_repair_policy(c: Checks) -> None:
    c.equal("the default repair policy is valid", validate_repair_policy(RepairPolicy()), [])
    c.check("a negative limit is not", bool(validate_repair_policy(RepairPolicy(max_repairs=-1))))
    policy = RepairPolicy(enabled=False, max_repairs=7)
    c.equal("the policy survives a round trip", RepairPolicy.from_dict(policy.to_dict()), policy)

    failures = [
        {"test": f"t.py::test_{i}", "message": f"assert {i} == 0", "location": f"t.py:{i}"}
        for i in range(12)
    ]
    note = repair_note(RepairStep(at_turn=3, command="pytest -q", failures=failures))
    c.check("the note is marked as the harness speaking", note.startswith(HARNESS_PREFIX))
    c.check(
        "it gives the command, the test, the place and the reason",
        all(part in note for part in ("pytest -q", "t.py::test_1", "t.py:1", "assert 1 == 0")),
        note,
    )
    c.check("a long list is cut", "t.py::test_10" not in note and "and 2 more" in note, note)
    c.check("but counted in full", "Failing: 12" in note)

    raw = repair_note(RepairStep(at_turn=3, command="make", detail="undefined symbol"))
    c.check("with no named tests it falls back to the output", "undefined symbol" in raw)

    spoke = [{"role": "user", "content": "task"}, {"role": "assistant", "content": []}]
    noted = with_note(spoke, "hello")
    c.equal("a note after the agent's own last word is a new user message", len(noted), 3)
    c.equal("and leaves the original alone", (noted[-1]["role"], len(spoke)), ("user", 2))


def check_restart_policy(c: Checks) -> None:
    c.equal("the default restart policy is valid", validate_restart_policy(RestartPolicy()), [])
    c.check("a negative limit is not", bool(validate_restart_policy(RestartPolicy(max_restarts=-1))))
    policy = RestartPolicy(enabled=False, max_restarts=7)
    c.equal("the policy survives a round trip", RestartPolicy.from_dict(policy.to_dict()), policy)

    edit = {"tool": "write_file", "arguments": {"path": "a.py"}, "success": True}
    for reason, opening in OPENINGS.items():
        summary = restart_summary(reason, [edit], [])
        c.check(
            f"{reason}: the new agent is told why and what was changed",
            summary.startswith(opening) and "a.py" in summary,
            summary,
        )
        # It is the same model; saying otherwise would invite it to distrust work
        # for a reason that is not true.
        c.check("  ...and not that a weaker model did it", "weaker" not in summary)
    c.check("a failing check is passed on", "test_x" in restart_summary("failed_checks", [edit], [], "test_x"))
    c.check("an attempt with no calls still has a summary", bool(restart_summary("agent_loop", [], [])))


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m Recovery.selftest")
    parser.add_argument(
        "--offline",
        action="store_true",
        help="accepted for symmetry with the other packages; every check is already offline",
    )
    parser.parse_args(argv)

    # Every retry below is deliberate, so the warnings they emit are noise here
    # -- and being unbuffered on stderr, they would otherwise all land above the
    # first check rather than beside the one that caused them.
    logging.getLogger("recovery").setLevel(logging.CRITICAL)

    c = Checks()
    check_policy(c)
    check_classification(c)
    check_retry_after(c)
    check_retry_call(c)
    check_retry_log(c)
    check_model_client(c)
    check_tool_call_validation(c)
    check_loop_detection(c)
    check_context_policy(c)
    check_escalation_policy(c)
    check_repair_policy(c)
    check_restart_policy(c)
    check_agent_config(c)

    failures = c.failures
    print(f"\n{len(c.results) - len(failures)}/{len(c.results)} checks passed")
    for name, _, detail in failures:
        print(f"  FAIL  {name}  {detail}")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
