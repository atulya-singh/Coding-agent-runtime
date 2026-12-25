"""Turn pytest's terminal output into counts.

Best-effort: `parse` returns None if there is no summary, and callers then use the
exit code. Commands are not rewritten, since they may not be plain pytest calls.
"""
from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

#: The duration that ends pytest's summary line, which tells it from other
#: lines that mention "passed".
_DURATION = re.compile(r"\bin\s+[\d.]+\s*(?:s|seconds?)\b")

_COUNT = re.compile(
    r"(\d+)\s+(passed|failed|xfailed|xpassed|skipped|deselected|errors?|warnings?)\b"
)

#: Printed when no test matched: a broken task, not a solved one.
_NO_TESTS = re.compile(r"\bno tests ran\b", re.IGNORECASE)


@dataclass
class TestCounts:
    passed: int = 0
    failed: int = 0
    errors: int = 0
    skipped: int = 0
    xfailed: int = 0
    xpassed: int = 0
    deselected: int = 0
    collected_nothing: bool = False

    @property
    def graded(self) -> int:
        """Tests that returned a verdict. Skipped, deselected and xfailed do not count."""
        return self.passed + self.failed + self.errors

    @property
    def pass_rate(self) -> Optional[float]:
        return self.passed / self.graded if self.graded else None

    def to_dict(self) -> dict:
        return {
            "passed": self.passed,
            "failed": self.failed,
            "errors": self.errors,
            "skipped": self.skipped,
            "xfailed": self.xfailed,
            "xpassed": self.xpassed,
            "deselected": self.deselected,
            "graded": self.graded,
            "pass_rate": self.pass_rate,
            "collected_nothing": self.collected_nothing,
        }

    def __str__(self) -> str:
        if self.collected_nothing:
            return "no tests ran"
        parts = [f"{self.passed} passed"]
        if self.failed:
            parts.append(f"{self.failed} failed")
        if self.errors:
            parts.append(f"{self.errors} errors")
        if self.skipped:
            parts.append(f"{self.skipped} skipped")
        return ", ".join(parts)


_FIELD_FOR_WORD = {
    "passed": "passed",
    "failed": "failed",
    "error": "errors",
    "errors": "errors",
    "skipped": "skipped",
    "xfailed": "xfailed",
    "xpassed": "xpassed",
    "deselected": "deselected",
}


def parse(output: str) -> Optional[TestCounts]:
    """Read the last pytest summary line in `output`, or None if there isn't one."""
    if not output:
        return None

    for line in reversed(output.splitlines()):
        line = line.strip().strip("=").strip()
        if not line:
            continue

        if _NO_TESTS.search(line):
            return TestCounts(collected_nothing=True)

        matches = _COUNT.findall(line)
        if not matches or not _DURATION.search(line):
            continue

        counts = TestCounts()
        recognised = False
        for number, word in matches:
            field_name = _FIELD_FOR_WORD.get(word)
            if field_name:  # "3 warnings" is real but not a verdict; skip it
                setattr(counts, field_name, getattr(counts, field_name) + int(number))
                recognised = True
        if recognised:
            return counts

    return None


def parse_result(result) -> Optional[TestCounts]:
    """Parse a SandboxResult. pytest writes its summary to stdout, but a crashing
    run can put the tail on stderr, so both are considered."""
    return parse(result.stdout) or parse(result.stderr)


# ---- which tests failed, and why -------------------------------------------

_SUMMARY_HEADER = re.compile(r"^=+ short test summary info =+$")
#: The brackets are matched as a unit because a parameter can contain " - ".
_SUMMARY_LINE = re.compile(r"^(?:FAILED|ERROR) ([^\[]+?(?:\[.*?\])?)(?: - (.*))?$")
#: "____ TestThing.test_it[case] ____", the title above one failure's traceback.
_SECTION_HEADER = re.compile(r"^_+ (.+?) _+$")
_LOCATION = re.compile(r"^(\S+\.py:\d+): ")

MAX_FAILURE_MESSAGE_CHARS = 600


@dataclass
class TestFailure:
    #: The pytest node id, so it can be pasted straight back into a command.
    test: str
    message: str = ""
    #: file:line of the deepest frame, where pytest printed one.
    location: str = ""

    def to_dict(self) -> dict:
        return {"test": self.test, "message": self.message, "location": self.location}


def parse_failures(output: str) -> List[TestFailure]:
    """The failures pytest named, in order. Empty means "could not tell".

    Full messages come from each test's own section; the summary cuts them short.
    """
    lines = (output or "").splitlines()
    starts = [i for i, line in enumerate(lines) if _SUMMARY_HEADER.match(line)]
    if not starts:
        return []

    sections = _failure_sections(lines[: starts[-1]])
    failures = []
    for line in lines[starts[-1] + 1 :]:
        match = _SUMMARY_LINE.match(line)
        if not match:
            continue
        test, reason = match.group(1), match.group(2) or ""
        # A list per title: two files can each have a test_it.
        found = sections.get(_section_title(test))
        message, location = found.pop(0) if found else ("", "")
        message = message or reason
        if len(message) > MAX_FAILURE_MESSAGE_CHARS:
            message = message[: MAX_FAILURE_MESSAGE_CHARS - 3] + "..."
        failures.append(TestFailure(test, message, location))
    return failures


def _section_title(node_id: str) -> str:
    """tests/test_a.py::TestB::test_c[x] is printed above its traceback as
    TestB.test_c[x]; a file that would not import is printed as its path."""
    name, bracket, case = node_id.partition("[")
    parts = name.split("::")
    return ".".join(parts[1:]) + bracket + case if len(parts) > 1 else node_id


def _failure_sections(lines: List[str]) -> Dict[str, List[Tuple[str, str]]]:
    sections: Dict[str, List[Tuple[str, str]]] = {}
    title, errors, location = "", [], ""

    def close() -> None:
        if title:
            sections.setdefault(title, []).append(("\n".join(errors), location))

    for line in lines:
        header = _SECTION_HEADER.match(line)
        # "_ _ _ _ _" only separates two frames of the same traceback.
        if header and header.group(1).strip("_ "):
            close()
            title = re.sub(r"^ERROR (?:collecting|at \w+ of) ", "", header.group(1))
            errors, location = [], ""
        elif re.match(r"^E\s", line):
            errors.append(line[1:].strip())
        elif _LOCATION.match(line):
            location = _LOCATION.match(line).group(1)
    close()
    return sections
