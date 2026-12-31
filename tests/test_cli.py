from __future__ import annotations

import csv
import importlib
import json
import textwrap
from pathlib import Path

import pytest
import yaml
from rich.text import Text
from typer.testing import CliRunner

from tembench import __version__
from tembench.cli import app

runner = CliRunner()


def test_version_without_subcommand():
    result = runner.invoke(app, ["--version"])
    assert result.exit_code == 0, result.output
    assert result.output == f"{__version__}\n"


def test_help_lists_version_and_commands():
    result = runner.invoke(app, ["--help"])
    assert result.exit_code == 0, result.output
    # Rich can insert ANSI styles between the two dashes of a long option in CI.
    help_text = Text.from_ansi(result.output).plain
    assert "--version" in help_text
    assert "plan" in help_text


@pytest.fixture
def bench_dir(tmp_path: Path) -> Path:
    """Create a minimal benchmark config and run it."""
    cfg = tmp_path / "bench.yaml"
    cfg.write_text(textwrap.dedent("""\
        benchmarks:
          - name: echo_test
            cmd: "echo {n}"
        grid:
          n: [1, 2]
        limits:
          timeout_sec: 5
          warmups: 0
          repeats: 1
    """))
    out = tmp_path / "out"
    result = runner.invoke(app, ["run", "--config", str(cfg), "--out-dir", str(out), "--quiet"])
    assert result.exit_code == 0, result.output
    return out


def test_run_creates_jsonl(bench_dir: Path):
    assert (bench_dir / "runs.jsonl").exists()


def test_run_output_clearly_summarizes_results(tmp_path: Path):
    cfg = tmp_path / "bench.yaml"
    cfg.write_text(textwrap.dedent("""\
        benchmarks:
          - name: echo_test
            cmd: "echo {n}"
        grid:
          n: [1]
        limits:
          warmups: 0
          repeats: 1
    """))
    result = runner.invoke(
        app, ["run", "--config", str(cfg), "--out-dir", str(tmp_path / "out")]
    )
    assert result.exit_code == 0, result.output
    assert "Run complete" in result.output
    assert "Successful" in result.output
    assert "Raw benchmark data ready" in result.output
    assert "Next step" in result.output


def _broken_config(tmp_path: Path) -> Path:
    cfg = tmp_path / "bench.yaml"
    cfg.write_text(textwrap.dedent("""\
        benchmarks:
          - name: broken
            cmd: "definitely-not-a-real-command-xyz {n}"
        grid:
          n: [1, 2]
        limits:
          warmups: 0
          repeats: 1
    """))
    return cfg


def test_run_exits_non_zero_when_every_trial_fails(tmp_path: Path):
    result = runner.invoke(
        app,
        ["run", "--config", str(_broken_config(tmp_path)), "--out-dir", str(tmp_path / "out")],
    )
    assert result.exit_code == 1, result.output
    assert "No trial succeeded" in result.output


def test_run_shows_why_trials_did_not_succeed(tmp_path: Path):
    result = runner.invoke(
        app,
        ["run", "--config", str(_broken_config(tmp_path)), "--out-dir", str(tmp_path / "out")],
    )
    assert "Why trials did not succeed" in result.output
    assert "definitely-not-a-real-command-xyz" in result.output


def test_run_reports_failures_even_when_quiet(tmp_path: Path):
    result = runner.invoke(
        app,
        [
            "run",
            "--config", str(_broken_config(tmp_path)),
            "--out-dir", str(tmp_path / "out"),
            "--quiet",
        ],
    )
    assert result.exit_code == 1, result.output


def test_run_partial_failure_exits_non_zero(tmp_path: Path):
    cfg = tmp_path / "bench.yaml"
    cfg.write_text(textwrap.dedent("""\
        benchmarks:
          - name: half_broken
            cmd: "sh -c 'test {n} -lt 2'"
        grid:
          n: [1, 2]
        limits:
          warmups: 0
          repeats: 1
    """))
    out = tmp_path / "out"
    result = runner.invoke(app, ["run", "--config", str(cfg), "--out-dir", str(out)])
    assert result.exit_code == 1, result.output
    assert "failed or errored" in result.output

    allowed = runner.invoke(
        app, ["run", "--config", str(cfg), "--out-dir", str(out), "--allow-failures"]
    )
    assert allowed.exit_code == 0, allowed.output
    assert "Next step" in allowed.output


def test_summarize_refuses_to_overwrite_its_input(tmp_path: Path):
    runs = tmp_path / "runs.jsonl"
    original = b'{"bench": "b", "status": "ok", "wall_ms": 1.0}\n'
    runs.write_bytes(original)

    result = runner.invoke(app, ["summarize", "--runs", str(runs), "--out-csv", str(runs)])

    assert result.exit_code == 1, result.output
    assert "overwrite" in result.output
    assert runs.read_bytes() == original


def test_summarize_exits_non_zero_on_runs_without_successes(tmp_path: Path):
    runs = tmp_path / "runs.jsonl"
    runs.write_text('{"ts": "t", "status": "error", "bench": "b", "params": {"n": 1}}\n')
    out_csv = tmp_path / "summary.csv"
    result = runner.invoke(
        app, ["summarize", "--runs", str(runs), "--out-csv", str(out_csv)]
    )
    assert result.exit_code == 1, result.output
    assert "no successful trials" in result.output
    assert not out_csv.exists(), "an empty summary must not be presented as an artifact"


@pytest.mark.parametrize(
    "command, extra",
    [
        ("plot", ["--out-html"]),
        ("heatmap", ["--output"]),
        ("memory", ["--output"]),
        ("dashboard", ["--output"]),
        ("report", ["--output"]),
    ],
)
def test_chart_commands_refuse_an_empty_summary(tmp_path: Path, command, extra):
    empty = tmp_path / "summary.csv"
    empty.write_text("bench,n,impl,time_ms_median\n")
    result = runner.invoke(
        app,
        [command, "--summary", str(empty), *extra, str(tmp_path / f"{command}.html")],
    )
    assert result.exit_code == 1, result.output
    assert "no rows" in result.output


def test_summarize_reports_which_metric_it_used(bench_dir: Path):
    result = runner.invoke(
        app,
        [
            "summarize",
            "--runs", str(bench_dir / "runs.jsonl"),
            "--out-csv", str(bench_dir / "summary.csv"),
        ],
    )
    assert result.exit_code == 0, result.output
    assert "wall clock" in result.output


def test_summarize(bench_dir: Path):
    runs = bench_dir / "runs.jsonl"
    csv = bench_dir / "summary.csv"
    result = runner.invoke(app, ["summarize", "--runs", str(runs), "--out-csv", str(csv)])
    assert result.exit_code == 0
    assert csv.exists()
    assert "2 configuration(s)" in result.output
    assert "Summary ready" in result.output


def test_sysinfo():
    result = runner.invoke(app, ["sysinfo"])
    assert result.exit_code == 0
    assert "Platform" in result.output


def test_sysinfo_json_and_default_table(monkeypatch):
    info = {
        "platform": "Test OS",
        "python_version": "3.12",
        "processor": "",
        "architecture": "x86_64",
        "cpu_count_physical": 4,
        "cpu_count_logical": 8,
        "memory_total_gb": 16.5,
        "hostname": "test-host",
        "timestamp": "2026-01-01T00:00:00Z",
    }
    module = importlib.import_module("tembench.cli.commands.sysinfo")
    monkeypatch.setattr(module, "get_system_info", lambda: info)

    result = runner.invoke(app, ["sysinfo", "--json"])
    assert result.exit_code == 0, result.output
    assert json.loads(result.stdout) == info

    result = runner.invoke(app, ["sysinfo"])
    assert result.exit_code == 0, result.output
    assert "Platform" in result.output
    assert "Test OS" in result.output
    assert "CPU Frequency" not in result.output


def test_inspect(bench_dir: Path):
    runs = bench_dir / "runs.jsonl"
    result = runner.invoke(app, ["inspect", "--runs", str(runs), "--count", "5"])
    assert result.exit_code == 0
    assert "ok" in result.output


def test_plot_exports_fits_with_strict_strategy(bench_dir: Path):
    runs = bench_dir / "runs.jsonl"
    csv_path = bench_dir / "summary.csv"
    fits_path = bench_dir / "fits.csv"
    summarize = runner.invoke(
        app, ["summarize", "--runs", str(runs), "--out-csv", str(csv_path)]
    )
    assert summarize.exit_code == 0, summarize.output

    result = runner.invoke(
        app,
        [
            "plot",
            "--summary",
            str(csv_path),
            "--export-fits",
            str(fits_path),
            "--complexity-strategy",
            "strict",
        ],
    )
    assert result.exit_code == 0, result.output
    with fits_path.open(newline="") as f:
        header = next(csv.reader(f))
    assert "display_model" in header
    assert "empirical_exponent" in header


@pytest.mark.parametrize(
    "rows, y, expected_column",
    [
        (["g,a,100,", "g,a,1000,"], "time_ms_median", "time_ms_median"),
        (["g,a,100,fast", "g,a,1000,slow"], "label", "label"),
    ],
)
def test_plot_fails_when_no_points_can_be_drawn(
    tmp_path: Path, rows: list[str], y: str, expected_column: str
):
    summary = tmp_path / "empty.csv"
    summary.write_text("bench,impl,n,time_ms_median,label\n" + "\n".join(rows) + "\n")
    chart = tmp_path / "runtime.html"
    fits = tmp_path / "fits.csv"

    result = runner.invoke(
        app,
        [
            "plot",
            "--summary",
            str(summary),
            "--x",
            "n",
            "--y",
            y,
            "--output",
            str(chart),
            "--export-fits",
            str(fits),
        ],
    )

    assert result.exit_code == 1, result.output
    assert "No measured points to plot" in result.output
    assert "'n'" in result.output
    assert f"'{expected_column}'" in result.output
    assert not chart.exists()
    assert not fits.exists()


def test_plot_keeps_successful_points_when_some_durations_are_empty(tmp_path: Path):
    summary = tmp_path / "partial.csv"
    summary.write_text(
        "bench,impl,n,time_ms_median\ng,a,100,\ng,a,1000,10\n"
    )
    chart = tmp_path / "runtime.html"

    result = runner.invoke(
        app,
        [
            "plot",
            "--summary",
            str(summary),
            "--x",
            "n",
            "--y",
            "time_ms_median",
            "--no-fit",
            "--output",
            str(chart),
        ],
    )

    assert result.exit_code == 0, result.output
    assert chart.exists()


def test_report_autogenerates_fits_with_strict_strategy(bench_dir: Path):
    runs = bench_dir / "runs.jsonl"
    csv_path = bench_dir / "summary.csv"
    report_path = bench_dir / "report.html"
    summarize = runner.invoke(
        app, ["summarize", "--runs", str(runs), "--out-csv", str(csv_path)]
    )
    assert summarize.exit_code == 0, summarize.output

    result = runner.invoke(
        app,
        [
            "report",
            "--summary",
            str(csv_path),
            "--runs",
            str(runs),
            "--output",
            str(report_path),
            "--complexity-strategy",
            "strict",
        ],
    )
    assert result.exit_code == 0, result.output
    assert report_path.exists()
    assert "Complexity Analysis" in report_path.read_text()


def test_sort_bench_example_smoke(tmp_path: Path):
    example_cfg = Path("examples/sort_bench.yaml")
    data = yaml.safe_load(example_cfg.read_text(encoding="utf-8"))
    data["grid"]["n"] = [100, 1000]
    data["grid"]["impl"] = ["random", "sorted"]
    data["limits"]["warmups"] = 0
    data["limits"]["repeats"] = 1
    data["limits"]["timeout_sec"] = 5
    data.pop("pin_cpu", None)

    cfg = tmp_path / "sort_bench.yaml"
    cfg.write_text(yaml.safe_dump(data, sort_keys=False))
    out = tmp_path / "out"

    run_res = runner.invoke(
        app, ["run", "--config", str(cfg), "--out-dir", str(out), "--quiet"]
    )
    assert run_res.exit_code == 0, run_res.output

    summary_res = runner.invoke(
        app,
        [
            "summarize",
            "--runs",
            str(out / "runs.jsonl"),
            "--out-csv",
            str(out / "summary.csv"),
        ],
    )
    assert summary_res.exit_code == 0, summary_res.output

    plot_res = runner.invoke(
        app,
        [
            "plot",
            "--summary",
            str(out / "summary.csv"),
            "--out-html",
            str(out / "runtime.html"),
            "--no-fit",
        ],
    )
    assert plot_res.exit_code == 0, plot_res.output
    assert (out / "runtime.html").exists()


def test_inspect_shows_why_a_trial_failed(tmp_path: Path):
    runs = tmp_path / "runs.jsonl"
    runs.write_text(
        '{"ts": "t", "status": "error", "bench": "b", "cmd": "nope", '
        '"params": {"n": 1}, "stderr": "spawn-failed-xyz"}\n'
    )
    result = runner.invoke(app, ["inspect", "--runs", str(runs)])
    assert result.exit_code == 0, result.output
    assert "spawn-failed-xyz" in result.output
    assert "Errors" in result.output


def test_inspect_filters_before_count_and_keeps_whole_file_stats(tmp_path: Path):
    runs = tmp_path / "runs.jsonl"
    runs.write_text(
        '{"bench":"sort","status":"failed","stderr":"older failure"}\n'
        '{"bench":"sort_fast","status":"ok"}\n'
        '{"bench":"sort","status":"failed","stderr":"latest failure"}\n'
        '{"bench":"sort_fast","status":"failed","stderr":"other benchmark"}\n'
        '{"bench":"sort","status":"error","stderr":"other status"}\n'
    )
    args = ["inspect", "--runs", str(runs), "--bench", "sort", "--status", "failed", "--count", "1"]
    result = runner.invoke(app, args)
    assert result.exit_code == 0, result.output
    assert "latest failure" in result.output
    assert "older failure" not in result.output
    assert "other benchmark" not in result.output
    assert "other status" not in result.output
    output = " ".join(result.output.split())
    assert "Total Runs 5" in output
    assert "Failed 3" in output


@pytest.mark.parametrize(
    "filters, message",
    [
        (["--bench", "sort"], "No trials for benchmark 'sort'."),
        (["--bench", "sort_fast", "--status", "failed"], "No trials for benchmark 'sort_fast' with status 'failed'."),
        (["--status", "failed"], "No trials with status 'failed'."),
    ],
)
def test_inspect_explains_unmatched_filters(tmp_path: Path, filters, message):
    runs = tmp_path / "runs.jsonl"
    runs.write_text('{"bench":"sort_fast","status":"ok"}\n')
    result = runner.invoke(app, ["inspect", "--runs", str(runs), *filters])
    assert result.exit_code == 0, result.output
    assert message in result.output
    assert "Recent Runs" not in result.output


def test_inspect_shows_self_reported_durations(tmp_path: Path):
    runs = tmp_path / "runs.jsonl"
    runs.write_text(
        '{"ts": "t", "status": "ok", "bench": "b", "cmd": "prog", '
        '"params": {"n": 1}, "wall_ms": 90.0, "reported_ms": 1.25}\n'
    )
    result = runner.invoke(app, ["inspect", "--runs", str(runs)])
    assert result.exit_code == 0, result.output
    assert "1.250" in result.output
    assert "90.00" in result.output


def test_plot_prints_the_fitted_classes_with_confidence(tmp_path: Path):
    summary = tmp_path / "summary.csv"
    summary.write_text(
        "bench,impl,n,time_ms_median\n"
        + "".join(
            f"b,linear,{n},{n * 0.001}\n" for n in [1000, 4000, 16000, 64000, 256000]
        )
    )
    result = runner.invoke(
        app,
        ["plot", "--summary", str(summary), "--out-html", str(tmp_path / "rt.html")],
    )
    assert result.exit_code == 0, result.output
    assert "Complexity fits" in result.output
    assert "Confidence" in result.output
    assert "high" in result.output


@pytest.mark.parametrize("existing", [False, True])
def test_plot_rejects_conflicting_fit_options_before_writing(tmp_path: Path, existing: bool):
    chart = tmp_path / "runtime.html"
    fits = tmp_path / "fits.csv"
    if existing:
        chart.write_bytes(b"previous chart")
        fits.write_bytes(b"previous fits")

    result = runner.invoke(
        app,
        ["plot", "--summary", str(_sweep(tmp_path)), "--output", str(chart), "--no-fit", "--export-fits", str(fits)],
    )
    assert result.exit_code == 1, result.output
    assert "--no-fit" in result.output and "--export-fits" in result.output
    if existing:
        assert chart.read_bytes() == b"previous chart"
        assert fits.read_bytes() == b"previous fits"
    else:
        assert not chart.exists()
        assert not fits.exists()


def test_plot_rejects_conflicting_fit_options_before_reading_summary(tmp_path: Path):
    summary = tmp_path / "summary.csv"
    summary.touch()
    fits = tmp_path / "fits.csv"
    result = runner.invoke(
        app,
        ["plot", "--summary", str(summary), "--output", "-", "--export-fits", str(fits), "--no-fit"],
    )
    assert result.exit_code == 1, result.output
    assert "--no-fit" in result.stdout and "--export-fits" in result.stdout
    assert not fits.exists()


def test_plot_without_out_html_emits_only_json_on_stdout(tmp_path: Path):
    """The chart JSON is meant to be piped; nothing else may share stdout."""
    import json as _json

    summary = tmp_path / "summary.csv"
    summary.write_text(
        "bench,impl,n,time_ms_median\n"
        + "".join(f"b,linear,{n},{n * 0.001}\n" for n in [1000, 4000, 16000, 64000])
    )
    result = runner.invoke(
        app,
        [
            "plot",
            "--summary", str(summary),
            "--out-html", "-",
            "--export-fits", str(tmp_path / "fits.csv"),
        ],
    )
    assert result.exit_code == 0, result.output
    assert _json.loads(result.stdout), "stdout must parse as the Vega-Lite spec"
    assert (tmp_path / "fits.csv").exists()


def test_summarize_distinguishes_no_successes_from_no_timings(tmp_path: Path):
    runs = tmp_path / "runs.jsonl"
    runs.write_text('{"ts": "t", "status": "ok", "bench": "b", "params": {"n": 1}}\n')
    result = runner.invoke(
        app,
        ["summarize", "--runs", str(runs), "--out-csv", str(tmp_path / "s.csv")],
    )
    assert result.exit_code == 1, result.output
    assert "usable duration" in result.output


@pytest.mark.parametrize("filename", ["summary.csv", "fits.csv", "runs.jsonl", "provenance.json"])
def test_report_refuses_to_overwrite_its_inputs(tmp_path: Path, filename: str):
    summary = tmp_path / "summary.csv"
    summary.write_text("bench,n,time_ms_median\nb,10,1\nb,100,10\nb,1000,100\n")
    fits = tmp_path / "fits.csv"
    fits.write_text("bench,model,formula\nb,O(1),constant\n")
    # The report discovers both of these inputs without explicit options.
    (tmp_path / "runs.jsonl").write_text('{"bench":"b","status":"ok","wall_ms":1}\n')
    (tmp_path / "provenance.json").write_text('{"seed":42}\n')
    source = tmp_path / filename
    original = source.read_bytes()

    result = runner.invoke(app, ["report", "--summary", str(summary), "--fits", str(fits), "--output", str(source)])

    assert result.exit_code == 1, result.output
    assert "overwrite" in result.output
    assert source.read_bytes() == original


def test_report_rejects_a_hard_link_to_explicit_runs(tmp_path: Path):
    summary = tmp_path / "summary.csv"
    summary.write_text("bench,n,time_ms_median\nb,10,1\n")
    runs = tmp_path / "trials.jsonl"
    original = b'{"bench":"b","status":"ok","wall_ms":1}\n'
    runs.write_bytes(original)
    output = tmp_path / "report.html"
    output.hardlink_to(runs)

    result = runner.invoke(app, ["report", "--summary", str(summary), "--runs", str(runs), "--output", str(output)])

    assert result.exit_code == 1, result.output
    assert "overwrite" in result.output
    assert runs.read_bytes() == original


def test_report_warns_when_it_cannot_describe_the_benchmark_machine(tmp_path: Path):
    summary = tmp_path / "summary.csv"
    summary.write_text("bench,impl,n,time_ms_median\nb,a,100,1.0\n")
    result = runner.invoke(
        app,
        ["report", "--summary", str(summary), "--output", str(tmp_path / "r.html")],
    )
    assert result.exit_code == 0, result.output
    assert "No provenance snapshot found" in result.output


@pytest.mark.parametrize("contents", ['{"system": ', '[]'])
def test_report_rejects_an_invalid_explicit_provenance_file(tmp_path: Path, contents: str):
    summary = tmp_path / "summary.csv"
    summary.write_text("bench,impl,n,time_ms_median\nb,a,100,1.0\n")
    provenance = tmp_path / "provenance-ci.json"
    provenance.write_text(contents)
    output = tmp_path / "report.html"

    result = runner.invoke(
        app,
        [
            "report",
            "--summary",
            str(summary),
            "--provenance",
            str(provenance),
            "--output",
            str(output),
        ],
    )

    assert result.exit_code == 1, result.output
    assert "Cannot read provenance file" in result.output
    assert provenance.name in result.output.replace("\n", "")
    assert not output.exists()


def test_report_keeps_fallback_for_a_damaged_neighbor_provenance_file(tmp_path: Path):
    summary = tmp_path / "summary.csv"
    summary.write_text("bench,impl,n,time_ms_median\nb,a,100,1.0\n")
    (tmp_path / "provenance.json").write_text('{"system": ')
    output = tmp_path / "report.html"

    result = runner.invoke(
        app, ["report", "--summary", str(summary), "--output", str(output)]
    )

    assert result.exit_code == 0, result.output
    assert "Auto-detected provenance" in result.output
    assert output.exists()


def test_report_auto_detects_provenance_next_to_the_summary(bench_dir: Path):
    summarize = runner.invoke(
        app,
        [
            "summarize",
            "--runs", str(bench_dir / "runs.jsonl"),
            "--out-csv", str(bench_dir / "summary.csv"),
        ],
    )
    assert summarize.exit_code == 0, summarize.output

    assert (bench_dir / "provenance.json").exists()
    result = runner.invoke(
        app,
        [
            "report",
            "--summary", str(bench_dir / "summary.csv"),
            "--output", str(bench_dir / "report.html"),
        ],
    )
    assert result.exit_code == 0, result.output
    assert "Auto-detected provenance" in result.output
    assert "Recorded when the benchmark ran" in (bench_dir / "report.html").read_text()


def test_report_survives_a_summary_too_short_to_fit(tmp_path: Path):
    """One row per series cannot be fitted; that must not crash the report."""
    summary = tmp_path / "summary.csv"
    summary.write_text("bench,impl,n,time_ms_median\nb,a,100,1.0\n")
    output = tmp_path / "r.html"
    result = runner.invoke(
        app, ["report", "--summary", str(summary), "--output", str(output)]
    )
    assert result.exit_code == 0, result.output
    assert "Not enough input sizes" in result.output
    assert output.exists()
    assert "Complexity Analysis" not in output.read_text()


def test_chart_commands_infer_axes_for_an_unconventional_grid(tmp_path: Path):
    """The whole pipeline must work for a sweep not named `n`/`impl`."""
    summary = tmp_path / "summary.csv"
    rows = ["bench,algorithm,vertices,time_ms_median,peak_rss_mb_median"]
    for algo, coeff in [("dijkstra", 0.01), ("bellman", 0.05)]:
        for v in [100, 1000, 10000, 100000]:
            rows.append(f"g,{algo},{v},{v * coeff},12.0")
    summary.write_text("\n".join(rows) + "\n")

    result = runner.invoke(
        app, ["plot", "--summary", str(summary), "--out-html", str(tmp_path / "rt.html")]
    )
    assert result.exit_code == 0, result.output
    assert "x = vertices" in result.output
    assert "series = algorithm" in result.output
    assert "Algorithm" in result.output, "the fits table must be keyed by the real axis"

    for command in ["heatmap", "memory", "dashboard"]:
        res = runner.invoke(
            app,
            [command, "--summary", str(summary), "--output", str(tmp_path / f"{command}.html")],
        )
        assert res.exit_code == 0, f"{command}: {res.output}"
        assert "x = vertices" in res.output


def test_explicit_axis_flags_still_win(tmp_path: Path):
    summary = tmp_path / "summary.csv"
    rows = ["bench,algorithm,vertices,time_ms_median"]
    for algo in ["a", "b"]:
        for v in [100, 1000, 10000]:
            rows.append(f"g,{algo},{v},{v * 0.01}")
    summary.write_text("\n".join(rows) + "\n")

    result = runner.invoke(
        app,
        [
            "plot",
            "--summary", str(summary),
            "--x", "vertices",
            "--color", "algorithm",
            "--out-html", str(tmp_path / "rt.html"),
        ],
    )
    assert result.exit_code == 0, result.output
    assert "inferred; override" not in result.output


def test_plot_explains_itself_when_no_input_size_axis_exists(tmp_path: Path):
    summary = tmp_path / "summary.csv"
    summary.write_text("bench,impl,time_ms_median\ng,a,1.0\n")
    result = runner.invoke(
        app, ["plot", "--summary", str(summary), "--out-html", str(tmp_path / "r.html")]
    )
    assert result.exit_code == 1, result.output
    assert "which column is the input size" in result.output


def _sweep(tmp_path: Path, memory: bool = True) -> Path:
    summary = tmp_path / "summary.csv"
    rows = ["bench,impl,n,time_ms_median" + (",peak_rss_mb_median" if memory else "")]
    for bench in ["p", "q"]:
        for impl, k in [("a", 0.001), ("b", 0.002)]:
            for n in [1000, 10000, 100000, 1000000]:
                rows.append(f"{bench},{impl},{n},{n * k}" + (",12.0" if memory else ""))
    summary.write_text("\n".join(rows) + "\n")
    return summary


@pytest.mark.parametrize(
    "command, extra, message",
    [
        ("memory", [], "no memory columns"),
        ("heatmap", ["--y", "bogus"], "'bogus' (from --y)"),
        ("heatmap", ["--value", "nonexistent"], "'nonexistent' (from --value)"),
        ("plot", ["--y", "nonexistent"], "'nonexistent' (from --y)"),
        ("plot", ["--color", "bogus"], "'bogus' (from --color)"),
    ],
)
def test_chart_commands_refuse_a_metric_or_axis_that_is_not_there(tmp_path: Path, command, extra, message):
    """Quietly charting something else would present the wrong metric as the asked-for one."""
    out = tmp_path / "out.html"
    result = runner.invoke(
        app, [command, "--summary", str(_sweep(tmp_path, memory=False)), *extra, "--output", str(out)]
    )
    assert result.exit_code == 1, result.output
    assert message in result.output
    assert not out.exists()


@pytest.mark.parametrize("axes", [["--x", "n", "--y", "n"], ["--y", "n"]])
def test_heatmap_rejects_the_same_column_on_both_axes(tmp_path: Path, axes: list[str]):
    out = tmp_path / "heatmap.html"
    result = runner.invoke(
        app, ["heatmap", "--summary", str(_sweep(tmp_path)), *axes, "--output", str(out)]
    )
    assert result.exit_code == 1, result.output
    assert "--x and --y must use different columns" in result.output
    assert "'n'" in result.output
    assert not out.exists()


def test_heatmap_writes_html_for_distinct_axes(tmp_path: Path):
    out = tmp_path / "heatmap.html"
    result = runner.invoke(
        app, ["heatmap", "--summary", str(_sweep(tmp_path)), "--x", "n", "--y", "impl", "--output", str(out)]
    )
    assert result.exit_code == 0, result.output
    page = out.read_text(encoding="utf-8")
    assert "<!DOCTYPE html>" in page
    assert 'id="tb-chart-specs"' in page


@pytest.mark.parametrize("command", ["plot", "dashboard", "memory", "heatmap"])
def test_chart_commands_filter_by_bench(tmp_path: Path, command):
    out = tmp_path / f"{command}.html"
    ok = runner.invoke(app, [command, "--summary", str(_sweep(tmp_path)), "--bench", "p", "--output", str(out)])
    assert ok.exit_code == 0, ok.output
    assert '"q"' not in out.read_text()
    missing = runner.invoke(app, [command, "--summary", str(_sweep(tmp_path)), "--bench", "zzz", "--output", str(out)])
    assert missing.exit_code == 1 and "No rows for bench 'zzz'" in missing.output


def test_plot_names_the_fit_grouping_rather_than_no_series(tmp_path: Path):
    result = runner.invoke(
        app, ["plot", "--summary", str(_sweep(tmp_path)), "--output", str(tmp_path / "rt.html")]
    )
    assert result.exit_code == 0, result.output
    assert "(none)" not in result.output
    assert "one per bench × impl" in result.output


def test_plot_flags_a_close_rival_from_the_caveat_code(tmp_path: Path):
    """The machine-readable code, not the wording of the note, marks ambiguity."""
    import pandas as pd

    from tembench.cli.app import console
    from tembench.cli.commands.plot import print_fits

    fits = pd.DataFrame([{
        "impl": "a", "model": "O(n)", "display_model": "O(n)", "formula": "T(n) ≤ n",
        "runner_up": "O(n log n)", "confidence": "medium",
        "confidence_notes": "reworded note", "caveats": "ambiguous-class,poor-fit",
    }])
    with console.capture() as captured:
        print_fits(fits, ["impl"])
    assert "O(n) ≈ O(n log n)" in captured.get()


def test_log_axes_can_be_forced_linear(tmp_path: Path):
    import json as _json

    result = runner.invoke(
        app, ["plot", "--summary", str(_sweep(tmp_path)), "--no-fit", "--no-log-x", "--no-log-y", "--output", "-"]
    )
    assert result.exit_code == 0, result.output
    spec = _json.loads(result.stdout)
    enc = spec["spec"]["layer"][0]["encoding"]
    assert enc["x"]["scale"].get("type") != "log" and enc["y"]["scale"].get("type") != "log"


def test_compare_refuses_an_empty_summary_without_a_traceback(tmp_path: Path):
    empty = tmp_path / "empty.csv"
    empty.write_text("")
    result = runner.invoke(
        app, ["compare", "--current", str(empty), "--baseline", str(_sweep(tmp_path)), "--output", str(tmp_path / "c.html")]
    )
    assert result.exit_code == 1
    assert "has no rows" in " ".join(result.output.split())
    assert "Traceback" not in result.output


def test_compare_says_how_many_were_slower_and_how_many_missing(tmp_path: Path):
    baseline = _sweep(tmp_path)
    current = tmp_path / "current.csv"
    lines = baseline.read_text().splitlines()
    slower = lines[1].rsplit(",", 2)
    current.write_text("\n".join([lines[0], f"{slower[0]},{float(slower[1]) * 2},{slower[2]}", *lines[2:-1]]) + "\n")
    result = runner.invoke(
        app, ["compare", "--current", str(current), "--baseline", str(baseline), "--output", str(tmp_path / "c.html")]
    )
    assert result.exit_code == 1
    output = " ".join(result.output.replace("│", " ").split())
    assert "1 slower than the baseline by more than 5% + 1 measured by the baseline but missing now" in output


def test_damaged_records_are_reported_and_strict_preserves_existing_summary(tmp_path: Path):
    runs = tmp_path / "runs.jsonl"
    runs.write_bytes(
        b'{"status":"ok","wall_ms":4}\n\n{"truncated"\nnull\n42\n\xff\n'
        b'{"params":[]}\n{"params":{"n":[]}}\n{"status":"ok","wall_ms":6}\n'
    )
    out = tmp_path / "summary.csv"
    out.write_text("previous")
    args = ["summarize", "--runs", str(runs), "--out-csv", str(out)]
    strict = runner.invoke(app, [*args, "--strict"])
    assert strict.exit_code == 1
    assert "6 malformed record(s), first at line 3" in strict.output
    assert out.read_text() == "previous"
    normal = runner.invoke(app, args)
    assert normal.exit_code == 0, normal.output
    assert "6 malformed record(s)" in normal.output
    with out.open() as handle:
        row = next(csv.DictReader(handle))
    assert float(row["time_ms_median"]) == 5
    assert int(row["ok"]) == 2


def test_inspect_keeps_last_matching_record_and_displays_markup_literally(tmp_path: Path):
    runs = tmp_path / "runs.jsonl"
    runs.write_text(
        '{"status":"failed","stderr":"old message"}\n'
        '{"status":"error","cmd":null,"wall_ms":"bad","stderr":"[/unmatched] new message"}\n'
        '[]\n{"status":"ok","wall_ms":5}\n'
    )
    result = runner.invoke(app, ["inspect", "--runs", str(runs), "--status", "error", "-n", "1"])
    assert result.exit_code == 0, result.output
    assert "[/unmatched] new message" in result.output
    assert "old message" not in result.output
    assert "1 malformed record" in result.output


def test_report_recomputes_fits_unless_explicitly_supplied(tmp_path: Path):
    summary = tmp_path / "summary.csv"
    summary.write_text("bench,n,time_ms_median\nb,10,1\nb,100,10\nb,1000,100\n")
    fits = tmp_path / "fits.csv"
    fits.write_text("bench,model,formula\nb,O(1),older fit\n")
    out = tmp_path / "report.html"
    args = ["report", "--summary", str(summary), "--output", str(out)]
    assert runner.invoke(app, args).exit_code == 0
    assert "older fit" not in out.read_text(encoding="utf-8")
    assert runner.invoke(app, [*args, "--fits", str(fits)]).exit_code == 0
    assert "older fit" in out.read_text(encoding="utf-8")


def test_csv_parse_error_has_actionable_diagnostic(tmp_path: Path):
    summary = tmp_path / "summary.csv"
    summary.write_text('n,impl,time_ms_median\n1,"unclosed,10')
    result = runner.invoke(app, ["plot", "--summary", str(summary)])
    assert result.exit_code == 1
    assert "Cannot read summary" in result.output


def test_append_only_counts_this_invocation(tmp_path: Path):
    cfg = tmp_path / "bench.yaml"
    runs = tmp_path / "runs.jsonl"
    runs.write_text('{"status":"ok","wall_ms":5}')
    cfg.write_text('benchmarks: [{name: b, cmd: "missing-command-xyz"}]\nlimits: {warmups: 0, repeats: 1}\n')
    args = ["run", "--append", "--config", str(cfg), "--out-dir", str(tmp_path), "--quiet"]
    assert runner.invoke(app, args).exit_code == 1
    cfg.write_text('benchmarks: [{name: b, cmd: "{python} -V"}]\nlimits: {warmups: 0, repeats: 1}\n')
    assert runner.invoke(app, args).exit_code == 0
    assert len(runs.read_text().splitlines()) == 3


def test_reel_rejects_missing_explicit_runs_before_rendering(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    import sys

    summary = tmp_path / "summary.csv"
    summary.write_text("bench,n,time_ms_median\nb,10,1\nb,100,10\nb,1000,100\n")
    missing = tmp_path / "typo.jsonl"
    output = tmp_path / "reel.mp4"
    poster = tmp_path / "poster.png"
    # A correct CLI diagnostic does not need the optional renderer at all.
    monkeypatch.setitem(sys.modules, "tembench.reel.render", None)
    result = runner.invoke(app, [
        "reel", "--summary", str(summary), "--runs", str(missing),
        "--output", str(output), "--poster", str(poster),
    ])
    assert result.exit_code == 2, result.output
    assert "typo.jsonl" in result.output
    assert "does not exist" in result.output
    assert not output.exists()
    assert not poster.exists()


@pytest.mark.parametrize(
    "command, option",
    [
        ("report", "--output"),
        ("dashboard", "--output"),
        ("memory", "--output"),
        ("heatmap", "--output"),
        ("plot", "--output"),
        ("plot", "--export-fits"),
    ],
)
def test_output_file_rejects_directory(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, command: str, option: str
):
    monkeypatch.chdir(tmp_path)
    Path("charts").mkdir()
    Path("summary.csv").write_text("n,impl,time_ms_median\n100,a,1\n1000,a,10\n")
    result = runner.invoke(app, [command, "--summary", "summary.csv", option, "charts"])
    assert result.exit_code == 2, result.output
    assert "charts" in result.output and "directory" in result.output.lower()
    assert "Traceback" not in result.output
    assert set(tmp_path.rglob("*")) == {tmp_path / "charts", tmp_path / "summary.csv"}


def test_reel_without_matplotlib_points_to_the_checkout(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    """TempoBench is not on PyPI, so the hint must not send people there for it."""
    import sys

    summary = tmp_path / "summary.csv"
    summary.write_text("bench,n,time_ms_median\nb,10,1\nb,100,10\nb,1000,100\n")
    monkeypatch.setitem(sys.modules, "tembench.reel.render", None)
    result = runner.invoke(app, ["reel", "--summary", str(summary), "--output", str(tmp_path / "reel.mp4")])
    assert result.exit_code == 1, result.output
    assert '-e ".[reel]"' in result.output
    assert "tembench[reel]" not in result.output
