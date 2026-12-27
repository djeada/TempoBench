"""`tembench validate` — check a config before committing to a full sweep."""

from __future__ import annotations

import math
import re
import shlex
from pathlib import Path

import typer
from rich.markup import escape
from rich.table import Table

from ...command import WINDOWS
from ...config import Config
from ...placeholders import format_cmd, template_fields
from ...runner.core import pinning_problem
from ...runner.grid import _run_grid_point
from ...runner.process import build_once
from ...runner.reported import MARKER_NAME
from ..app import app, console, fail, load_config_or_fail, print_heading

#: Tokens that only mean something to a shell.
_SHELL_OPERATORS = frozenset({"|", "||", "&&", ";", "&", ">", ">>", "<", "2>", "2>&1"})


def _smallest_point(cfg: Config) -> dict[str, object]:
    """Pick the smallest input without materializing the Cartesian product."""
    point = {axis: values[0] for axis, values in cfg.grid.items()}
    key = cfg.limits.growth_key
    if key and key in cfg.grid:
        numeric = (v for v in cfg.grid[key] if isinstance(v, (int, float)))
        point[key] = min(numeric, default=point[key])
    return point


@app.command()
def validate(
    config: Path = typer.Option(
        ..., exists=True, dir_okay=False, help="Path to YAML config"
    ),
    probe: bool = typer.Option(
        True,
        "--probe/--no-probe",
        help="Execute the smallest grid point once to check the command actually runs",
    ),
):
    """Check a config, show the planned sweep, and trial-run the smallest point.

    [bold]Example:[/bold]
        tembench validate --config examples/unique_bench.yaml

    A full sweep can take many minutes; this answers in seconds whether the
    command runs at all and whether the configured metric will be available.
    """
    cfg = load_config_or_fail(config)
    points = math.prod(len(values) for values in cfg.grid.values())
    reps = cfg.limits.repeats
    trials = len(cfg.benchmarks) * points * (reps + cfg.limits.warmups)

    print_heading("Validating Config", config=config, metric=cfg.limits.metric)

    grid_table = Table(title="Sweep", box=None, title_style="bold")
    grid_table.add_column("Axis")
    grid_table.add_column("Values", justify="right")
    grid_table.add_column("Range", overflow="fold")
    for axis, values in cfg.grid.items():
        marker = " [dim](growth key)[/dim]" if axis == cfg.limits.growth_key else ""
        span = f"{values[0]} … {values[-1]}" if len(values) > 1 else str(values[0])
        grid_table.add_row(f"{escape(axis)}{marker}", str(len(values)), escape(span))
    if cfg.grid:
        console.print(grid_table)
        console.print()
    console.print(
        f"[dim]Plan[/dim]  {len(cfg.benchmarks)} benchmark(s) x {points} grid point(s) "
        f"x ({reps} repeat(s) + {cfg.limits.warmups} warm-up(s)) = "
        f"[bold]{trials}[/bold] process launch(es)"
    )

    if cfg.grid and cfg.limits.growth_key and cfg.limits.growth_key not in cfg.grid:
        console.print(
            f"[yellow]![/yellow] limits.growth_key is {escape(repr(cfg.limits.growth_key))}, which is "
            "not a grid axis — prune_on_timeout will have nothing to prune."
        )

    sizes = len(set(cfg.grid.get(cfg.limits.growth_key or "", [])))
    if 0 < sizes < 4:
        console.print(
            f"[yellow]![/yellow] Only {sizes} input size(s): a complexity fit needs at "
            "least 4 to separate neighbouring classes."
        )

    # A thin protocol is the most common cause of a confidently wrong class: the
    # noise it leaves is consistent across the sweep, so it bends the curve
    # rather than scattering the points, and nothing downstream can detect it.
    if reps < 3:
        console.print(
            f"[yellow]![/yellow] repeats={reps} leaves too few samples to filter "
            "outliers reliably. Use 5 or more."
        )
    if cfg.limits.warmups == 0:
        console.print(
            "[yellow]![/yellow] warmups=0: the first, cold measurement of each grid "
            "point is kept. Cold allocator and cache state inflate small inputs, "
            "which tilts the whole curve upward."
        )

    point = _smallest_point(cfg)
    console.print()
    for bench in cfg.benchmarks:
        expanded = format_cmd(bench.cmd, point)
        console.print(f"[dim]{escape(bench.name)}[/dim]  {escape(expanded)}")
        used = template_fields(bench.cmd)
        unused = [axis for axis, values in cfg.grid.items() if len(values) > 1 and axis not in used]
        if unused:
            console.print(
                f"    [yellow]![/yellow] Unused grid axis in this command: {escape(', '.join(unused))}. "
                "Changing these values repeats the same command."
            )
        # Without a shell, `a | b` runs `a` with "|" and "b" as arguments — which
        # usually still exits 0, so the probe alone would not catch it.
        try:
            operators = frozenset(
                token for token in shlex.split(expanded)
                if token in _SHELL_OPERATORS or re.match(r"\d*>>?[^=>]", token)
            )
        except ValueError:
            operators = frozenset()
        if operators and not WINDOWS:
            console.print(
                f"    [yellow]![/yellow] {escape(' '.join(sorted(operators)))} is passed to the "
                "program as a literal argument: commands run without a shell. Wrap "
                "the command in sh -c '…' if it needs one."
            )

    if not probe:
        return

    console.print()
    console.print(f"[bold]Probing the smallest grid point[/bold] {escape(str(point)) if point else '(no grid)'}")
    failures: list[tuple[str, str, str]] = []
    for bench in cfg.benchmarks:
        # A compiled benchmark's command does not exist until it is built.
        build_error = build_once(bench)
        if build_error:
            failures.append((bench.name, "build failed", build_error))
            continue
        result = _run_grid_point(
            bench,
            point,
            cfg.limits.timeout_sec,
            warmups=0,
            repeats=1,
            retries=0,
            poll_interval_sec=cfg.limits.rss_poll_interval_sec,
            metric=cfg.limits.metric,
            cpu=cfg.pin_cpu if pinning_problem(cfg) is None else None,
        )[0]
        if result.status != "ok":
            lines = (result.stderr or result.stdout or "").strip().splitlines()
            failures.append((bench.name, result.status, lines[-1] if lines else ""))
            continue

        detail = f"{result.wall_ms:.1f} ms wall" if result.wall_ms is not None else "ran"
        if result.reported_ms is not None:
            detail += f", {result.reported_ms:.3f} ms self-reported"
        console.print(f"  [green]✓[/green] {escape(bench.name)}  [dim]{detail}[/dim]")

        if result.reported_ms is None and cfg.limits.metric == "auto":
            console.print(
                f"    [yellow]![/yellow] No {MARKER_NAME} marker, so wall-clock time will "
                "be used — process startup will be included in every measurement."
            )

    if failures:
        for name, status, message in failures:
            console.print(f"  [red]✗[/red] {escape(name)}  [red]{status}[/red]  {escape(message)}")
        raise fail(f"{len(failures)} benchmark(s) did not run.")

    console.print()
    console.print("[green bold]✓ Config is runnable[/green bold]")
