"""Findings, the report that collects them, and how it is rendered."""

from __future__ import annotations

import json
import math
from dataclasses import asdict, dataclass, field

SEVERITIES = ("critical", "warning", "info")


class UserError(Exception):
    """A problem with the input that the person running the tool can fix."""


@dataclass
class Finding:
    id: str
    severity: str
    title: str
    evidence: str
    why: str
    next_step: str
    details: dict = field(default_factory=dict)

    def __post_init__(self):
        if self.severity not in SEVERITIES:
            raise ValueError(f"unknown severity: {self.severity}")


@dataclass
class Report:
    summary: dict = field(default_factory=dict)
    findings: list = field(default_factory=list)
    checks_run: list = field(default_factory=list)
    checks_skipped: list = field(default_factory=list)

    def add(self, *args, **kwargs) -> Finding:
        finding = Finding(*args, **kwargs)
        self.findings.append(finding)
        return finding

    def ran(self, name: str):
        self.checks_run.append(name)

    def skipped(self, name: str, reason: str):
        self.checks_skipped.append({"check": name, "reason": reason})

    def sorted_findings(self) -> list:
        return sorted(self.findings, key=lambda f: SEVERITIES.index(f.severity))

    def count(self, severity: str) -> int:
        return sum(f.severity == severity for f in self.findings)

    def to_json(self) -> str:
        payload = {
            "summary": self.summary,
            "findings": [asdict(f) for f in self.sorted_findings()],
            "checks_run": self.checks_run,
            "checks_skipped": self.checks_skipped,
        }
        return json.dumps(_plain(payload), indent=2, ensure_ascii=False, allow_nan=False)

    def to_markdown(self) -> str:
        lines = ["# Model Doctor checkup", ""]
        for key, value in self.summary.items():
            label = key.replace("_", " ").capitalize()
            if isinstance(value, dict):
                if value:
                    lines += [f"- **{label}:**"]
                    lines += [f"  - {k}: {_show(v)}" for k, v in value.items()]
            else:
                lines.append(f"- **{label}:** {_show(value)}")
        counts = ", ".join(f"{self.count(s)} {s}" for s in SEVERITIES)
        lines += ["", f"## Findings ({counts})", ""]
        if not self.findings:
            lines += [
                "The checks below found nothing. That covers only what was run; "
                "it does not prove the model is healthy.",
                "",
            ]
        for number, f in enumerate(self.sorted_findings(), 1):
            lines += [
                f"### {number}. [{f.severity.upper()}] {f.title}",
                "",
                f"- **Evidence:** {f.evidence}",
                f"- **Why it matters:** {f.why}",
                f"- **Next step:** {f.next_step}",
                f"- **Check:** `{f.id}`",
                "",
            ]
        lines += ["## Checks run", ""] + [f"- {name}" for name in self.checks_run]
        if self.checks_skipped:
            lines += ["", "## Checks skipped", ""]
            lines += [f"- {s['check']}: {s['reason']}" for s in self.checks_skipped]
        return "\n".join(lines) + "\n"


def _show(value) -> str:
    if isinstance(value, bool) or value is None:
        return str(value)
    if isinstance(value, float):
        return f"{value:.4g}"
    if isinstance(value, (list, tuple)):
        return ", ".join(_show(v) for v in value) if value else "none"
    if isinstance(value, dict):
        return ", ".join(f"{k} {_show(v)}" for k, v in value.items())
    return str(value)


def _plain(value):
    """Turn numpy scalars and NaN into values that strict JSON accepts."""
    if isinstance(value, dict):
        return {str(k): _plain(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_plain(v) for v in value]
    if hasattr(value, "item"):
        value = value.item()
    if isinstance(value, float) and not math.isfinite(value):
        return None
    if value is None or isinstance(value, (bool, int, float, str)):
        return value
    return str(value)
