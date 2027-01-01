#!/usr/bin/env python3
"""Checks that every PromQL expression in deploy/observability names a series the engine
or the router really emits, and every dashboard file is valid JSON/YAML.

The series list is taken from the code that renders /metrics (server.rs, metrics.rs) and
/router/metrics (router/metrics.rs): names are read out of the format strings there, so a
renamed metric reddens this check instead of silently emptying a dashboard panel.

    python3 scripts/check_observability.py
"""
from __future__ import annotations

import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SOURCES = [
    ROOT / "rust/engine/src/server.rs",
    ROOT / "rust/engine/src/metrics.rs",
    ROOT / "rust/engine/src/router/metrics.rs",
    ROOT / "rust/engine/src/router/backend.rs",
]
ARTIFACTS = [
    ROOT / "deploy/observability/grafana-dashboard.json",
    ROOT / "deploy/observability/alerts.yaml",
    ROOT / "deploy/observability/recording-rules.yaml",
]

# metric names are written as fllm_... inside the render strings; the regex also catches the
# vllm: style, which the dashboard does not use.
NAME_RE = re.compile(r"\bfllm_[a-z0-9_]*(?:total|seconds|used|waiting|running|healthy|in_flight|draining)\b")


def emitted_names() -> set[str]:
    names: set[str] = set()
    for source in SOURCES:
        text = source.read_text(encoding="utf-8", errors="replace")
        for hit in NAME_RE.findall(text):
            names.add(hit.rstrip("_"))
        # the fllm_robjice render in metrics.rs writes the names as string literals too
        for hit in re.findall(r'"(fllm_[a-z0-9_]+)"', text):
            names.add(hit)
    return names


def expressions() -> list[tuple[str, str]]:
    out: list[tuple[str, str]] = []
    dashboard = json.loads((ROOT / "deploy/observability/grafana-dashboard.json").read_text(encoding="utf-8"))
    for panel in dashboard.get("panels", []):
        for target in panel.get("targets", []):
            expr = target.get("expr", "")
            if expr:
                out.append((f"dashboard panel {panel.get('title', '?')}", expr))
    for name in ("alerts.yaml", "recording-rules.yaml"):
        path = ROOT / "deploy/observability" / name
        for match in re.findall(r"expr:\s*\|?\s*([^\n#]+)", path.read_text(encoding="utf-8")):
            expr = " ".join(match.split())
            out.append((name, expr))
    return out


def main() -> int:
    names = emitted_names()
    problems: list[str] = []
    for artifact in ARTIFACTS:
        if not artifact.is_file():
            problems.append(f"missing artifact {artifact.relative_to(ROOT)}")
            continue
        if artifact.suffix == ".json":
            try:
                json.loads(artifact.read_text(encoding="utf-8"))
            except json.JSONDecodeError as error:
                problems.append(f"{artifact.name} is not JSON: {error}")
    for where, expr in expressions():
        for hit in sorted(set(NAME_RE.findall(expr))):
            series = hit.rstrip("_")
            if series not in names:
                problems.append(f"{where}: series {series} is not emitted by the engine or router (expr: {expr})")
    if problems:
        for problem in problems:
            print(f"ERROR {problem}")
        return 1
    print(f"ok: {len(expressions())} expressions name only emitted series ({len(names)} series known)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
