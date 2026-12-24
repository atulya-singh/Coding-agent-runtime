"""Phase 6: the recovery manager. Strategies A to F.

A leaf package on purpose. It imports nothing from Agent, Sandbox, Execution,
Evaluation, State or Tasks, so every one of them can call into it without a
cycle and without dragging the rest of the system into a unit test.

plan.md Phase 6 lists six strategies. This package holds the policy for each one,
plus the failure taxonomy they are written in:

    A  retry                 retry.py    -- absorb what the agent could not have
                                            helped: timeouts, drops, rate limits
    B  retry with context    context.py  -- name what the agent did wrong and
                                            hand it back: bad calls, loops
    C  rollback              rollback.py    -- rebuild from the last good
                                            checkpoint (driven from Agent/run.py)
    D  escalate model        escalation.py  -- hand a stuck task to a stronger
                                            model (driven from Agent/run.py)
    E  verifier-guided       repair.py      -- show a finished agent the tests it
                                            broke (driven from Agent/run.py)
    F  restart               restart.py     -- same files, new conversation, when
                                            nothing else is left (driven from
                                            Agent/run.py)

The split between A and B is the useful one. A is invisible to the agent by
design -- a rate limit is not something it can act on, and telling it would only
spend context. B is the opposite: the only thing that can fix the failure is the
agent, so the failure is the message.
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
