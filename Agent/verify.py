"""Check an agent's claim that it is done, using only tests it could have run itself.

Runs in the agent's container after the diff is collected. Feedback, not a grade.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import List

from Evaluation.evaluator import DEFAULT_BUILD_TIMEOUT
from Evaluation.pytest_report import parse_failures, parse_result
from Sandbox import Sandbox
from Tasks.schema import Task

from .loop import truncate

MAX_DETAIL_CHARS = 3000

SETUP, BUILD, PUBLIC_TESTS = "setup", "build", "public_tests"


@dataclass
class Verification:
    """The first check that failed, or `passed` if none did."""

    passed: bool
    stage: str = ""
    command: str = ""
    detail: str = ""
    #: {test, message, location} dicts, when the output named the tests.
    failures: List[dict] = field(default_factory=list)

    @property
    def repairable(self) -> bool:
        """Can the agent be sent back to fix this?

        Not if setup broke: the repair container would fail the same way.
        """
        return not self.passed and self.stage != SETUP

    def to_dict(self) -> dict:
        return {
            "passed": self.passed,
            "stage": self.stage,
            "command": self.command,
            "detail": self.detail,
            "failures": self.failures,
        }


def verify(sandbox: Sandbox, task: Task, setup_timeout: float) -> Verification:
    # Setup again, because the agent may have changed a dependency.
    checks = [(SETUP, step, setup_timeout) for step in task.setup]
    if task.build:
        checks.append((BUILD, task.build, DEFAULT_BUILD_TIMEOUT))
    if task.public_tests:
        checks.append((PUBLIC_TESTS, task.public_tests, float(task.resource_limit.timeout_seconds)))

    for stage, command, timeout in checks:
        result = sandbox.run_command(command, timeout=timeout)
        if result.timed_out:
            return Verification(False, stage, command, f"It did not finish within {timeout:g}s.")

        if stage == PUBLIC_TESTS:
            counts = parse_result(result)
            if counts is not None and counts.collected_nothing:
                return Verification(
                    False, stage, command,
                    "It matched no tests; the tests it selects were removed or renamed.",
                )
        if not result.success:
            output = "\n".join(part for part in (result.stdout, result.stderr) if part.strip())
            failures = parse_failures(result.stdout) if stage == PUBLIC_TESTS else []
            return Verification(
                False, stage, command, truncate(output.strip(), MAX_DETAIL_CHARS),
                [failure.to_dict() for failure in failures],
            )
    return Verification(True)
