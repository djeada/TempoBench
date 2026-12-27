"""`tembench inspect` — preview recent runs in a table."""

from __future__ import annotations

import json
import math
from collections import Counter, deque
from pathlib import Path
from typing import Optional

import typer
from rich.markup import escape
from rich.panel import Panel
from rich.table import Table
from rich.text import Text

from ...summarize import ReadDiagnostics, iter_jsonl
from ..app import app, console


def _measurement(value: object, decimals: int) -> str:
    try:
        number = float(str(value))
    except ValueError:
        return "-"
    return f"{number:.{decimals}f}" if math.isfinite(number) and number >= 0 else "-"


@app.command()
def inspect(
    runs: Path = typer.Option(
        Path("artifacts/runs.jsonl"),
        exists=True,
        dir_okay=False,
        help="Path to JSONL runs",
    ),
    count: int = typer.Option(
        10, "--count", "-n", min=1, help="Number of runs to show"
    ),
    status: Optional[str] = typer.Option(
        None, help="Filter by status (ok, failed, error, timeout, skipped)"
    ),
    bench: Optional[str] = typer.Option(
        None, metavar="NAME", help="Filter recent runs by exact benchmark name"
    ),
):
    """Quickly preview recent runs with detailed statistics.

    Filters apply before --count. Statistics cover the whole file.

    [bold]Example:[/bold]
        tembench inspect --runs artifacts/runs.jsonl --count 5
        tembench inspect --status failed
        tembench inspect --bench sort --status failed --count 3
    """
    counts: Counter[str] = Counter()
    shown: deque[dict] = deque(maxlen=count)
    diagnostics = ReadDiagnostics()
    for rec in iter_jsonl(runs, diagnostics):
        counts[str(rec.get("status"))] += 1
        if status is not None and rec.get("status") != status:
            continue
        if bench is not None and rec.get("bench") != bench:
            continue
        shown.append(rec)
    if diagnostics.skipped:
        console.print(f"[yellow]![/yellow] {diagnostics.message()}")
    if not counts:
        console.print("[yellow]No runs found in the file.[/yellow]")
        return

    console.print()
    stats_table = Table(show_header=False, box=None, padding=(0, 2))
    stats_table.add_column("", style="dim")
    stats_table.add_column("", style="bold")
    stats_table.add_row("Total Runs", str(sum(counts.values())))
    stats_table.add_row("Successful", f"[green]{counts.get('ok', 0)}[/green]")
    for label, key, style in (
        ("Failed", "failed", "red"),
        ("Errors", "error", "red"),
        ("Timeouts", "timeout", "yellow"),
        ("Skipped", "skipped", "yellow"),
    ):
        value = counts.get(key, 0)
        stats_table.add_row(label, f"[{style}]{value}[/{style}]" if value else "0")

    console.print(Panel(stats_table, title="Run Statistics", border_style="blue"))
    console.print()

    if not shown:
        name_filter = f" for benchmark {bench!r}" if bench is not None else ""
        status_filter = f" with status {status!r}" if status is not None else ""
        console.print(f"No trials{name_filter}{status_filter}.", markup=False)
        return

    table = Table(title=f"Recent Runs (last {len(shown)})")
    table.add_column("Status", justify="center")
    table.add_column("Wall (ms)", justify="right")
    table.add_column("Reported (ms)", justify="right")
    table.add_column("Memory (MB)", justify="right")
    table.add_column("Command", max_width=40)
    table.add_column("Params")

    for rec in shown:
        status_val = rec.get("status", "")
        status_display = {
            "ok": "[green]✓ ok[/green]",
            "failed": "[red]✗ failed[/red]",
            "error": "[red]✗ error[/red]",
            "timeout": "[yellow]⏱ timeout[/yellow]",
            "skipped": "[yellow]⊘ skipped[/yellow]",
        }.get(status_val, escape(status_val))

        wall_ms = rec.get("wall_ms")
        reported_ms = rec.get("reported_ms")
        peak_rss = rec.get("peak_rss_mb")

        table.add_row(
            status_display,
            _measurement(wall_ms, 2),
            _measurement(reported_ms, 3),
            _measurement(peak_rss, 2),
            Text(str(rec.get("cmd") or "")[:40]),
            Text(json.dumps(rec.get("params", {}), ensure_ascii=False)),
        )

    console.print(table)

    # Diagnosing a failure is the main reason to reach for `inspect`, so the
    # command's own message gets the full width of its own section rather than
    # being squeezed into a table cell and wrapped mid-word.
    messages: dict[str, int] = {}
    for rec in shown:
        if rec.get("status") == "ok":
            continue
        text = str(rec.get("stderr") or rec.get("stdout") or "").strip()
        if text:
            line = text.splitlines()[-1].strip()
            messages[line] = messages.get(line, 0) + 1

    if messages:
        console.print()
        console.print("[red bold]Messages from unsuccessful trials[/red bold]")
        for line, occurrences in sorted(messages.items(), key=lambda item: -item[1]):
            suffix = f" [dim](x{occurrences})[/dim]" if occurrences > 1 else ""
            console.print(f"  {escape(line)}{suffix}")
