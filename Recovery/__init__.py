"""Phase 6: the recovery manager. Imports nothing from the other packages.

    A  retry                 retry.py       timeouts, drops, rate limits
    B  retry with context    context.py     tell the agent about bad calls and loops
    C  rollback              rollback.py    rebuild from the last good checkpoint
    D  escalate model        escalation.py  hand a stuck task to a stronger model
    E  verifier-guided       repair.py      show a finished agent the tests it broke
    F  restart               restart.py     same files, new conversation

Agent/run.py drives C to F.
"""
from .context import (
    DEFAULT_FAILURE_THRESHOLD,
    DEFAULT_MAX_NUDGES,
    DEFAULT_REPEAT_THRESHOLD,
    DEFAULT_WINDOW,
    HARNESS_PREFIX,
    ContextAdvisor,
    ContextPolicy,
    Guidance,
    call_failed,
    describe_parameters,
    validate_context_policy,
    validate_tool_call,
)
from .escalation import (
    DEFAULT_LADDER,
    EscalationPolicy,
    EscalationStep,
    next_model,
    summarize_attempt,
    validate_escalation_policy,
)
from .failures import Failure, FailureType, classify, retry_after_seconds
from .repair import (
    DEFAULT_MAX_REPAIRS,
    RepairPolicy,
    RepairStep,
    describe_failures,
    repair_note,
    validate_repair_policy,
)
from .restart import (
    DEFAULT_MAX_RESTARTS,
    FAILED_CHECKS,
    RestartPolicy,
    RestartStep,
    restart_summary,
    validate_restart_policy,
)
from .retry import (
    DEFAULT_BASE_DELAY,
    DEFAULT_MAX_DELAY,
    DEFAULT_MAX_RETRIES,
    DEFAULT_MULTIPLIER,
    MAX_RETRY_AFTER,
    MIN_JITTER,
    RetryAttempt,
    RetryLog,
    RetryPolicy,
    retry_call,
    validate_policy,
)
from .rollback import RollbackStep, fatal_call, rollback_note, with_note

__all__ = [
    "FailureType",
    "Failure",
    "classify",
    "retry_after_seconds",
    "ContextPolicy",
    "ContextAdvisor",
    "Guidance",
    "validate_context_policy",
    "validate_tool_call",
    "describe_parameters",
    "call_failed",
    "HARNESS_PREFIX",
    "DEFAULT_REPEAT_THRESHOLD",
    "DEFAULT_FAILURE_THRESHOLD",
    "DEFAULT_MAX_NUDGES",
    "DEFAULT_WINDOW",
    "RollbackStep",
    "fatal_call",
    "rollback_note",
    "with_note",
    "EscalationPolicy",
    "EscalationStep",
    "validate_escalation_policy",
    "next_model",
    "summarize_attempt",
    "DEFAULT_LADDER",
    "RepairPolicy",
    "RepairStep",
    "validate_repair_policy",
    "describe_failures",
    "repair_note",
    "DEFAULT_MAX_REPAIRS",
    "RestartPolicy",
    "RestartStep",
    "validate_restart_policy",
    "restart_summary",
    "FAILED_CHECKS",
    "DEFAULT_MAX_RESTARTS",
    "RetryPolicy",
    "RetryAttempt",
    "RetryLog",
    "retry_call",
    "validate_policy",
    "DEFAULT_MAX_RETRIES",
    "DEFAULT_BASE_DELAY",
    "DEFAULT_MULTIPLIER",
    "DEFAULT_MAX_DELAY",
    "MIN_JITTER",
    "MAX_RETRY_AFTER",
]
