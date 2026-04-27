"""Rich-based live progress display for the Nano Banana pipeline.

Falls back to plain print() when rich is not installed.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Callable, Optional

_RICH_AVAILABLE = False
try:
    from rich.console import Console
    from rich.live import Live
    from rich.text import Text
    from rich.tree import Tree

    _RICH_AVAILABLE = True
except ImportError:
    pass

_SCORE_DOTS = 5
_THRESHOLD = 0.6  # matches verifier.py aggregate_verification_runs

_STATUS_ICONS = {
    "pending": "○",
    "running": "⟳",
    "ok": "✓",
    "error": "✗",
    "planned": "○",
}

_STATUS_STYLES = {
    "pending": "dim",
    "running": "bold yellow",
    "ok": "bold green",
    "error": "bold red",
    "planned": "bold blue",
}

# Actionable fix suggestions keyed on substrings of the claim text.
_CLAIM_FIXES: list[tuple[str, str]] = [
    ("useful modeling reference", "Consider a simpler subject or fewer --max_stages"),
    ("requested stage style", "Stage prompt may need stronger style constraints"),
    ("preserves", "Try --n_verifications 3 to average out variance"),
    ("separable", "Increase --criteria_count or simplify the prompt"),
    ("text", "Add 'No text, no labels' to the stage prompt"),
    ("clutter", "Add 'plain background, no clutter' to the stage prompt"),
]


def _dot_bar(normalized: float) -> str:
    filled = max(0, min(_SCORE_DOTS, round(normalized * _SCORE_DOTS)))
    return "●" * filled + "○" * (_SCORE_DOTS - filled)


def _fix_for_claim(claim_text: str) -> str:
    low = claim_text.lower()
    for keyword, suggestion in _CLAIM_FIXES:
        if keyword in low:
            return suggestion
    return "Re-run this stage or increase --n_verifications"


def _load_verification(verification_path: Optional[str]) -> Optional[dict]:
    if not verification_path:
        return None
    p = Path(verification_path)
    if not p.exists():
        return None
    try:
        return json.loads(p.read_text(encoding="utf-8"))
    except (json.JSONDecodeError, OSError):
        return None


class _PlainProgress:
    """Fallback when rich is not installed."""

    def __init__(self, title: str, granularity: int) -> None:
        self._title = title
        self._granularity = granularity

    def reset(self, stage_names: list[str]) -> None:
        print(f"\nPipeline — {self._title}")
        for name in stage_names:
            print(f"  ○ {name}")
        print()

    def update(self, name: str, status: str, result=None) -> None:
        icon = _STATUS_ICONS.get(status, "?")
        print(f"  [{icon}] {name}  [{status}]")
        if result is not None and getattr(result, "verification_path", None):
            verif = _load_verification(result.verification_path)
            if verif:
                _print_plain_rubric(verif, self._granularity)

    def append_blender_steps(self, steps: list[str]) -> None:
        print("\n── Blender MCP steps (pending) ──")
        for step in steps:
            print(f"  ○ {step}")
        print()

    def log(self, message: str) -> None:
        print(message)

    def as_callbacks(self) -> tuple[Callable, Callable]:
        return self.log, lambda name, status, result: self.update(name, status, result)


def _print_plain_rubric(verif: dict, granularity: int) -> None:
    mean = verif.get("mean_score")
    if mean is not None:
        bar = _dot_bar(float(mean))
        print(f"       score {bar}  {mean:.2f}")
        if float(mean) < _THRESHOLD:
            print(f"       ⚠ Below threshold — consider regenerating or tuning the prompt")
    runs = verif.get("runs", [])
    if runs:
        for claim in runs[0].get("claims", []):
            if not isinstance(claim, dict):
                continue
            raw = claim.get("score", 0)
            norm = float(raw) / granularity if granularity else 0.0
            bar = _dot_bar(norm)
            passed = claim.get("passed", True)
            label = str(claim.get("claim", ""))[:50]
            flag = " ⚠" if not passed else ""
            print(f"         {bar}  {norm:.2f}  {label}{flag}")
            if not passed:
                evidence = str(claim.get("evidence", ""))[:120]
                fix = _fix_for_claim(label)
                if evidence:
                    print(f"           Evidence: {evidence}")
                print(f"           Fix: {fix}")


if _RICH_AVAILABLE:

    class _RichProgress:
        def __init__(self, title: str, granularity: int) -> None:
            self._title = title
            self._granularity = granularity
            self._console = Console()
            self._stage_names: list[str] = []
            self._status: dict[str, str] = {}
            self._results: dict[str, object] = {}
            self._blender_steps: list[str] = []
            self._live: Optional[Live] = None

        def _build_tree(self) -> Tree:
            root = Tree(f"[bold]Pipeline[/bold] — {self._title}")
            for name in self._stage_names:
                st = self._status.get(name, "pending")
                icon = _STATUS_ICONS.get(st, "?")
                style = _STATUS_STYLES.get(st, "")
                label = Text(f"{icon} {name}", style=style)
                node = root.add(label)
                result = self._results.get(name)
                verif_path = getattr(result, "verification_path", None) if result else None
                verif = _load_verification(verif_path)
                if verif:
                    _attach_rubric_nodes(node, verif, self._granularity)
            if self._blender_steps:
                blender_node = root.add(
                    Text("── Blender MCP steps (pending) ──", style="bold cyan")
                )
                for step in self._blender_steps:
                    blender_node.add(Text(f"○ {step}", style="dim"))
            return root

        def reset(self, stage_names: list[str]) -> None:
            self._stage_names = list(stage_names)
            self._status = {s: "pending" for s in stage_names}
            self._results = {}
            self._blender_steps = []
            if self._live is None:
                self._live = Live(
                    self._build_tree(),
                    console=self._console,
                    refresh_per_second=4,
                    transient=False,
                )
                self._live.start()
            else:
                self._live.update(self._build_tree())

        def update(self, name: str, status: str, result=None) -> None:
            if name in self._status:
                self._status[name] = status
            if result is not None:
                self._results[name] = result
            if self._live:
                self._live.update(self._build_tree())

        def append_blender_steps(self, steps: list[str]) -> None:
            self._blender_steps = list(steps)
            if self._live:
                self._live.update(self._build_tree())
            else:
                self._console.print("\n── Blender MCP steps (pending) ──", style="bold cyan")
                for step in steps:
                    self._console.print(f"  ○ {step}", style="dim")

        def log(self, message: str) -> None:
            if self._live:
                self._live.console.log(message)
            else:
                self._console.print(message)

        def stop(self) -> None:
            if self._live:
                self._live.stop()
                self._live = None

        def as_callbacks(self) -> tuple[Callable, Callable]:
            return self.log, lambda name, status, result: self.update(name, status, result)

    def _attach_rubric_nodes(node, verif: dict, granularity: int) -> None:
        mean = verif.get("mean_score")
        if mean is None:
            return
        mean = float(mean)
        bar = _dot_bar(mean)
        score_style = "green" if mean >= _THRESHOLD else "bold red"
        node.label = Text(str(node.label)) + Text(f"  {bar} {mean:.2f}", style=score_style)
        if mean < _THRESHOLD:
            node.add(
                Text(
                    f"⚠ Below threshold — consider regenerating or adjusting the prompt",
                    style="bold red",
                )
            )
        runs = verif.get("runs", [])
        if not runs:
            return
        for claim in runs[0].get("claims", []):
            if not isinstance(claim, dict):
                continue
            raw = claim.get("score", 0)
            norm = float(raw) / granularity if granularity else 0.0
            bar = _dot_bar(norm)
            passed = claim.get("passed", True)
            label_text = str(claim.get("claim", ""))[:50]
            flag = " ⚠" if not passed else ""
            style = "dim green" if passed else "bold red"
            claim_node = node.add(Text(f"{bar}  {norm:.2f}  {label_text}{flag}", style=style))
            if not passed:
                evidence = str(claim.get("evidence", ""))[:120]
                fix = _fix_for_claim(label_text)
                if evidence:
                    claim_node.add(Text(f"Evidence: {evidence}", style="italic dim"))
                claim_node.add(Text(f"Fix: {fix}", style="yellow"))


def PipelineProgress(title: str, granularity: int = 10):
    """Factory: returns a Rich or plain-text progress instance."""
    if _RICH_AVAILABLE:
        return _RichProgress(title, granularity)
    return _PlainProgress(title, granularity)
