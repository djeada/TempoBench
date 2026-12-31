# TempoBench

A language-agnostic benchmarking CLI that runs any command with parameter sweeps, records timing and memory, estimates Big-O complexity with an honest confidence rating, and generates reports, all from a single YAML config.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/report-dark.png">
  <img src="docs/report-light.png" width="960" alt="A TempoBench report: merge sort in C++, Rust and Python, each fitted O(n log n) at high confidence, with the runtime chart on log axes">
</picture>

<sub>A report from <a href="examples/cross_language">examples/cross_language</a>: the same merge sort in three languages, 17× apart in speed, all O(n log n).</sub>

## Features

- **[Plan a sweep](docs/planning.md)** — preview commands, count launches and estimate the total timeout budget without executing any builds or trials.
- **[Resume a run](docs/resume.md)** — recover missing repetitions in serial or parallel, with checks for changed settings and damaged logs.
- **[Run a pipeline](docs/pipeline.md)** — turn a YAML file into a report and a verifiable set of artifacts. Add a baseline for [JSON, Markdown and JUnit results](docs/ci-exports.md).
- **Parameter sweeps** — define grids of inputs and implementations; every combination is executed with configurable repeats, warm-ups, and timeouts.
- **Parallel execution** — run grid points concurrently with `--workers`/`-j` to cut total benchmark time on multi-core machines.
- **Metrics collection** — wall-clock time and peak RSS are captured per trial using OS-native tools (`psutil`), with outlier filtering via Tukey fences.
- **Self-reported timing** — a benchmarked command can print its own inner timing so process startup is excluded from the measurement. See [Measuring the work, not the process](#measuring-the-work-not-the-process).
- **Complexity estimation** — observed runtimes are fitted against nine classes from O(1) to O(n² 2ⁿ) using constant detection, a short-series slope estimate, relative-error fits ranked by AIC, and a final growth check. The best model is selected and overlaid on plots.
- **Fit confidence** — every fitted class is reported with a confidence rating and the caveats behind it, so a class the measurements cannot support is never presented as though they did.
- **CI-ready exit codes** — a run in which trials failed, or a summary with nothing in it, exits non-zero instead of reporting success.
- **Interactive charts** — Vega-Lite charts with click-to-toggle legend, crosshair tooltips, and smooth fit curves. Data points shown as discrete markers, fit lines as smooth interpolated curves. Every grid axis besides the input size gets its own series, and grid points where no trial succeeded (or values a log axis cannot show) are left out with a note on the chart rather than drawn as zero.
- **Rich CLI output** — live progress bars, colored status tables, and system-info display powered by [Rich](https://github.com/Textualize/rich).
- **Reports & dashboards** — review complexity fits, trial outcomes, timings, and system information in a single HTML report. The dashboard combines runtime, memory, heatmap, and per-size distribution charts. Pages support light and dark themes and [offline export](#offline-reports).
- **Reels** — `tembench reel` turns a finished run into a ~25-second vertical video with a synthesised soundtrack, for sharing or teaching: the run replayed, every complexity class morphed through, and, for series that share a class, their curves collapsing into one. See [Reels](#reels).
- **Baseline comparison** — flag regressions against a previous run above a configurable threshold. The grid columns shared by both summaries must identify each row uniquely.
- **Reproducibility** — a provenance snapshot records the seed, invocation, and the CPU/memory of the machine that ran the benchmark. Reports read it back, so a report built on your laptop still describes the CI runner that produced the numbers.

## Installation

Requires Python 3.10+. Not published to PyPI yet, so install from a clone:

```bash
git clone https://github.com/djeada/TempoBench
cd TempoBench
pip install -e .
```

For `tembench reel`, add the `reel` extra (`pip install -e ".[reel]"`) and have
`ffmpeg` on the PATH.

For development, install the test tools, Matplotlib, and the offline renderer.

```bash
pip install -e ".[dev]"
pytest          # compiles the cross-language example if g++ and rustc exist
ruff check src tests
mypy
```

## Quickstart

Run the [short sorting example](examples/quickstart.yaml) from the repository root. It uses the current Python interpreter and needs no compiler.

```bash
tembench plan --config examples/quickstart.yaml
tembench pipeline --config examples/quickstart.yaml --out-dir artifacts/first
tembench verify --manifest artifacts/first/manifest.json --require-passed
```

Open `artifacts/first/report.html` to see eight configurations and their fitted curves. The example runs 40 measured trials and eight warm-ups. To continue after an interruption, repeat the pipeline command with `--resume`. Choose a fresh directory for an independent measurement.

Use `--bench py_sort --where impl=sorted` with `plan`, `run` or `pipeline` to select one input order. See [running and verifying a pipeline](docs/pipeline.md) for a baseline comparison and CI exit codes.

### Run individual steps

**1. Define a benchmark** in YAML (see [`examples/unique_bench.yaml`](examples/unique_bench.yaml)):

```yaml
benchmarks:
  - name: py_unique_count
    # {python} expands to the interpreter TempoBench runs under.
    cmd: "{python} examples/unique_impl.py --n {n} --impl {impl} --seed 42"

grid:
  n: [2000, 5000, 10000, 20000, 50000, 100000, 500000, 1000000]
  impl: ["quadratic", "sort_scan", "hash_set"]

limits:
  timeout_sec: 30
  warmups: 1         # discard the first, cold measurement per grid point
  repeats: 5         # enough samples for the median to mean something
  metric: reported   # the command times itself; see below
```

> The measurement protocol matters as much as the fitting. On this very
> benchmark, dropping to `warmups: 0, repeats: 2` leaves too few samples to
> filter outliers or trust a median, and every fit comes back rated **low**
> confidence. `tembench validate` warns about a protocol that thin before you
> spend time on it.

**2. Check it before committing to a full sweep:**

```bash
tembench validate --config examples/unique_bench.yaml
```

This prints the planned sweep, expands a sample command, and runs the cheapest
grid point once — so a typo, a missing interpreter, or a config that would
silently fall back to wall-clock timing surfaces in seconds rather than after a
long run. It exits non-zero if the command does not run.

**3. Run and analyze the sweep**

```bash
# Sequential (default)
tembench run --config examples/unique_bench.yaml --out-dir artifacts

# Parallel — 4 workers for faster execution
tembench run --config examples/unique_bench.yaml --out-dir artifacts -j 4

tembench summarize --runs artifacts/runs.jsonl --out-csv artifacts/summary.csv
tembench plot --summary artifacts/summary.csv --out-html artifacts/runtime.html
```

**4. Generate a full report:**

```bash
tembench report --summary artifacts/summary.csv
```

Choose a separate HTML file for `--output`. The report command refuses to
overwrite its inputs, including any `runs.jsonl` and `provenance.json` it
finds next to the summary.

### Offline reports

By default, the browser loads Vega from a CDN. To share interactive charts
with someone who has no network access, install the optional renderer on the
machine that generates the HTML.

```bash
pip install -e ".[offline]"
tembench report --summary artifacts/summary.csv --offline
tembench dashboard --summary artifacts/summary.csv --offline
```

The same `--offline` flag works with `plot`, `memory`, `heatmap`, and `compare`.
It embeds one copy of the renderer per page. The recipient only needs the HTML
file and a browser. Dashboard boxplots omit raw command lines and output.
Before sharing a report, check the grid values and recorded provenance,
which can include your working directory and the invocation.

Tables with eight or more rows have a local search field. Enter several words
to find rows containing all of them. Activate a column heading to sort ascending,
again for descending, and a third time to restore the original order.

`report` computes fits from the selected summary and axis options. To reuse a
specific export, pass `--fits artifacts/fits.csv`. A neighbouring fits file
could describe a previous run or a different metric, so it is only used on request.

## Examples

| Example | What it shows |
|---------|---------------|
| [`examples/quickstart.yaml`](examples/quickstart.yaml) | A small sort benchmark for trying the complete pipeline |
| [`examples/unique_bench.yaml`](examples/unique_bench.yaml) | Three ways to count unique values (O(n²), O(n log n), O(n)) in one sweep; `run_example.sh` runs the whole pipeline on it |
| [`examples/sort_bench.yaml`](examples/sort_bench.yaml) | Python's sort on random, sorted and reversed input |
| [`examples/cross_language`](examples/cross_language) | Seven algorithms, one per class, in C++, Rust and Python: checks that every language computes the same result and is fitted the same class |
| [`examples/top_100_algorithms`](examples/top_100_algorithms) | 100 Python algorithms fitted from deterministic step counts, with wall clock as supporting evidence |

### Choose your own grid names

In [custom_grid.yaml](examples/custom_grid.yaml), `--n {size} --impl {order}` passes each pair of grid values to the existing sort program. The summary keeps the names `size` and `order`. Use those names to put the input size on the horizontal axis and draw a separate series for each input order.

```bash
tembench validate --config examples/custom_grid.yaml --no-probe
tembench run --config examples/custom_grid.yaml --out-dir artifacts/custom
tembench summarize --runs artifacts/custom/runs.jsonl --out-csv artifacts/custom/summary.csv
tembench plot --summary artifacts/custom/summary.csv --x size --color order --output artifacts/custom/runtime.html
```

## CLI Commands

| Command       | Description                                                |
|---------------|------------------------------------------------------------|
| [`plan`](docs/planning.md) | Preview a sweep and its launch budget in text or JSON |
| [`pipeline`](docs/pipeline.md) | Run, analyze, report and optionally compare in one command |
| [`verify`](docs/pipeline.md#verify-a-downloaded-run) | Check the files listed in a pipeline manifest |
| `validate`    | Check a config and trial-run its cheapest grid point       |
| [`run`](docs/resume.md) | Execute selected benchmarks or resume an interrupted sweep |
| `summarize`   | Aggregate runs into CSV with medians, percentiles, counts  |
| `plot`        | Generate a runtime chart with optional Big-O fit overlay   |
| `report`      | Build a single-file HTML report                            |
| [`compare`](docs/ci-exports.md) | Detect regressions and export HTML, CSV, JSON, Markdown or JUnit |
| `dashboard`   | Create a multi-chart interactive dashboard                 |
| `inspect`     | Preview recent runs in a table                             |
| `memory`      | Generate a memory-usage chart                              |
| `heatmap`     | Generate a performance heatmap                             |
| `reel`        | Render a short vertical video of the run and its fit       |
| `sysinfo`     | Display system information for reproducibility (`--json` for machine-readable output) |

Run `tembench --help` or `tembench <command> --help` for full option details. Standalone chart and report commands take their output path as `--output` or `--out-html`, and `plot`, `dashboard`, `memory` and `heatmap` take `--bench` to chart one benchmark.

Axes switch to a log scale on their own when the values span more than 30×, which
timings across a sweep almost always do; `--log-x/--no-log-x` and
`--log-y/--no-log-y` force either (the heatmap's colour scale: `--log-color/--no-log-color`).
Every page follows the system's light or dark theme, with a toggle in the header,
and a series keeps its colour across every chart.

### Arbitrary grids

`n` and `impl` are the bundled examples' names, not requirements. Every command
reads the sweep axes off the summary: the input size is the numeric grid column
swept most widely, and the series is whatever axis is left. So this works with no
extra flags:

```yaml
grid:
  vertices: [100, 1000, 10000, 100000]
  algorithm: ["dijkstra", "bellman_ford"]
limits:
  growth_key: vertices     # which axis `prune_on_timeout` treats as the size
```

```
$ tembench plot --summary artifacts/summary.csv
Axes  x = vertices, series = algorithm (inferred; override with --x / --color)
```

Pass `--x` and `--color` to override the inference. Comparisons use the
shared grid columns when they uniquely identify each point.

## Reels

```bash
pip install -e ".[reel]"     # matplotlib draws the frames; ffmpeg encodes them
tembench reel --summary artifacts/summary.csv --title "Merge sort" --poster artifacts/reel.png
```

<img src="docs/reel.png" width="888" alt="Three frames of a reel for merge sort: O(√n) being tried and missing, the three languages collapsing onto one curve once their constant factors are divided out, and the verdict cards">

`tembench reel` turns a finished run into a ~25-second 1080×1920 MP4 with a
soundtrack, for sharing or teaching:

1. **Hook.** The surprising fact, posed as a question: *python is 17× slower
   than cpp. Does it scale worse?*
2. **Measure.** `runs.jsonl` is replayed in the order the trials actually ran.
   Each run drops into place, and a size's median lands once all its runs are in.
3. **Fit.** One curve per series morphs through every complexity class,
   simplest first. Lines tie each median to the curve, so you can see how badly
   O(1) or O(√n) misses, and a leaderboard ranks the classes by that miss.
4. **Verdict.** The bound and the class. When the series share a class, each is
   divided by its constant factor until all of them lie on one curve, which is
   what having the same Big-O means. Then they spring back and the result cards
   rise in, each with its confidence and the reason for any rating below high.

The soundtrack is synthesised from the same timeline, so nothing is sampled or
licensed:
- a warm pad moves from rest, through tension while the classes compete, to resolution;
- each trial lands with a marimba-like pluck pitched by input size, so a sweep is heard climbing;
- a class that misses badly sounds dull, and one that fits sounds bright;
- the winner gets an arpeggio;
- the collapse is a falling glide that lands on a single unison note.

The fits are the same ones as in `fits.csv` and the report. Options:
- `--speed 1.5` makes a ~15-second cut.
- `--no-audio` leaves the soundtrack out.
- `--width` sets the resolution.
- `--poster` also saves the final frame; with `--no-video`, it saves only that.
- `--bench`, `--x` and `--color` choose what to show, as for the charts.

`python examples/cross_language/run_all.py merge_sort --reels` benchmarks an
algorithm in three languages and renders its reel.

## Measuring the work, not the process

Timing a whole process also times everything around the work: interpreter or
runtime startup, dynamic linking, argument parsing, input generation. That
overhead is a **constant added to every reading**, and a constant is exactly
what destroys a complexity estimate — it flattens the curve most at small `n`,
where the signal is weakest.

Concretely: sweeping `examples/unique_impl.py` over `n = 50k … 800k`, the
self-reported timings of `sort_scan` and `hash_set` grow with measured exponents
of about 1.15. The wall-clock column of *the same trials* grows with exponents
of only 0.7–0.8, because ~25 ms of Python startup sits on top of every reading
and takes up a large share of the small ones. That is enough to move `hash_set`
from O(n log n) to O(n), and the smaller the inputs, the flatter wall clock
makes the curve.

To measure the work, have the command time its own hot section and print one
line on stdout:

```
TEMPOBENCH_MS: 12.345
```

The marker is deliberately trivial so any language can emit it — `:`, `=`, or a
space all work as the separator, and if it is printed more than once the last
valid occurrence wins. Put the marker on its own line of at most 64 KiB,
including the line ending. It may appear anywhere in stdout.
`examples/unique_impl.py` shows the pattern, and
[`examples/cross_language`](examples/cross_language) does the same in C++, Rust
and Python.

Then choose how durations are taken, via `limits.metric`:

| Value      | Behaviour                                                                    |
|------------|------------------------------------------------------------------------------|
| `auto`     | Default. Use the marker when the command prints one, else fall back to wall clock. |
| `reported` | Require the marker; a trial without one is recorded as failed.                |
| `wall`     | Always use wall-clock time of the whole process.                              |

TempoBench keeps wall time and any reported reading in `runs.jsonl`.
In `auto` mode, `summarize` uses reported time only when every successful
trial at that grid point supplied a valid reading. Otherwise it uses wall
time for the whole point. The `time_ms_*` columns hold the selected values
and `time_source` records the choice. Dashboard boxplots follow the same rule.

A switch between timing sources across input sizes can make process startup
look like a change in algorithmic growth. Fits flag this as `mixed-time-sources`.
Choose `metric: reported` to require consistent markers or `metric: wall` to
include startup across the sweep.

If the command cannot be modified, use wall clock but push `n` high enough that
the constant is negligible. TempoBench flags the fit as `overhead-dominated`
when it is not.

## Fit Confidence

Fitting requires at least two distinct measured input sizes. You can see the
confidence rating and its reasons in the terminal, chart tooltips, HTML report,
and the `confidence` and `confidence_notes` columns of `fits.csv`.

`fits.csv` names the best rival class in `runner_up` and records how far
behind it scored in `model_margin` — an ordinary ΔAIC, computed from the
relative residuals of each class's fit. When the rival is within 6 the terminal
prints the pair as `O(n log n) ≈ O(n²)`. Clean data decides by tens to a
couple of hundred (relative errors below 0.01% count as timer resolution, which
caps it); on a short, noisy sweep the margin collapses, and saying so is more
useful than picking one of the two and sounding certain. The margin is slightly negative
only when the tail check (see [Complexity Fitting](#complexity-fitting)) chose a
simpler class the score could not separate from the winner.

A fit is downgraded once per caveat that applies — one caveat gives `medium`,
two or more give `low`:

| Caveat               | Meaning                                                    |
|----------------------|------------------------------------------------------------|
| `few-points`         | Fewer than 4 distinct input sizes — classes cannot be separated. |
| `narrow-n-range`     | Input sizes span less than 8× (for an exponential class, less than 3 doublings). |
| `flat-signal`        | Durations span less than 2× — nothing grew enough to fit.  |
| `wide-exponent-ci`   | The bootstrap exponent interval is wider than 0.5.         |
| `overhead-dominated` | Over 50% of the largest reading is constant overhead.      |
| `ambiguous-class`    | Another class fits almost as well: ΔAIC under 6, or under 10 with fewer than 6 input sizes, where the noise itself is poorly estimated. The textbook 2 is too lenient for a nine-way contest on a handful of points. |
| `poor-fit`           | Even the best class misses the readings by over 20% on average — growth faster than any class, or a curve with a kink. |
| `exponent-mismatch`  | The bootstrap exponent interval lies outside the range the class produces — typically cache effects bending the curve between two classes. |
| `single-point-growth`| The series is flat except for the largest input size — one reading decides the class. |
| `constant-class`     | The fit is `O(1)`. A flat curve is also what a sweep that never reached large enough inputs looks like, so `O(1)` is never rated `high`. |
| `outlier-dropped`    | `O(1)` only after discarding one outlying reading (never the largest input). |
| `non-positive-timings` | Some durations are zero or negative — below timer resolution; they are left out of the exponent estimate. |
| `mixed-time-sources` | Input sizes in one series use different timing sources. |
| `thin-samples`       | Fewer than 3 trials per input size.                        |
| `unstable-timings`   | Repeated trials of one point disagree by over 50% of its median — usually a busy machine. |

Confidence is advisory: it never changes the fitted bound, only how much you
should trust the label on it. Rows with a missing or non-finite size or duration
are ignored, and a series needs two distinct remaining input sizes for a fit.
`fits.csv` carries the caveats twice: as prose in `confidence_notes`, and as
the codes above in `caveats`, for scripts and CI checks.

### Measure on a quiet machine

Timings are only as good as the machine that took them. A benchmark sharing a
CPU with a build, a video encode, or another benchmark will produce medians that
still trace a smooth curve — a smooth *wrong* curve. TempoBench flags this when
repeated trials of the same point disagree (`unstable-timings`), but the fix is
to run the sweep on an idle machine and, in CI, on a dedicated runner.

### What a measured class does and does not mean

A fit describes **elapsed time on the machine that ran it**, not the operation
count of the algorithm. Those diverge once an input stops fitting in cache: in
the example benchmark, `hash_set` performs a textbook O(n) number of operations
but measures around n^1.24 from 10⁴ to 5·10⁶ elements, because the memory
hierarchy, not the hash table, sets the pace at the top of that range. This is a
real property of the code on that hardware and TempoBench reports it faithfully;
it is not a substitute for analysing the algorithm.

[`examples/cross_language`](examples/cross_language) shows this from the other
side: binary search over 4 million elements measures as O(√n) in C++, Rust and
Python alike, and as O(log n) in all three once the array fits in cache. Its
README lists the other ways a benchmark ends up measuring the machine instead
of the algorithm: a branch predictor that has memorised the input, or a
hardware fast path for small operands.

If you want the operation count instead, have the command count operations and
emit that number through the marker. Nothing downstream inspects the units, so
the fit is over whatever you report — only the axis labels will still read "ms".
[`examples/top_100_algorithms`](examples/top_100_algorithms) takes this approach,
using deterministic Python step counts as the authoritative signal and treating
wall-clock timings as supporting evidence.

## Exit Codes

TempoBench is meant to run in CI, so commands fail loudly rather than producing
empty artifacts:

| Situation                                   | Exit | Override           |
|---------------------------------------------|------|--------------------|
| `pipeline` has failed trials, no usable timing or a baseline regression | 1 | — |
| `verify` detects missing or changed artifacts | 1 | — |
| `verify` checks an intact bundle from a failed pipeline | 0 | `--require-passed` makes it 1 |
| `validate` probe could not run the command  | 1    | `--no-probe`       |
| No trial succeeded                          | 1    | —                  |
| Some trials failed or errored               | 1    | `run --allow-failures` |
| Trials timed out or were skipped            | 0    | `--strict` makes it 1 |
| `summarize` found no usable timing         | 1    | —                  |
| `summarize` skipped malformed JSONL records but found usable timings | 0 | `--strict` makes it 1 |
| `compare` found ambiguous rows or an unusable baseline | 1 | — |
| A chart or report was asked for empty data  | 1    | —                  |
| `compare` detected a regression             | 1    | —                  |
| `compare`: a point the baseline measured has no timing now (all trials failed, or it is missing) | 1 | — |

### Recovering a partial run

Keep the original `provenance.json` and `runs.jsonl` together. Repeat the command with `--resume` and the same selection, worker count, seed and retries. The runner validates the checkpoint before executing any new trials. Its exit status includes earlier failures. [Recovery details and limitations](docs/resume.md) cover timeout pruning, duplicate parameters and older logs.

Sequential runs write each repetition as it finishes. Parallel workers return
a batch after each grid point. A new run overwrites `runs.jsonl` by default.
Use `run --append` to add another full sweep. Its exit code covers only the
new trials. It runs previously measured points again.

`inspect` and `summarize` warn about malformed records and identify the first
affected line. Use strict mode in CI to stop before writing a partial summary.

```bash
tembench inspect --runs artifacts/runs.jsonl --status failed -n 5
tembench summarize --strict --runs artifacts/runs.jsonl --out-csv artifacts/summary.csv
```

### Comparing against a baseline

Use `pipeline --baseline baseline/summary.csv` to produce all [CI exports](docs/ci-exports.md) during a sweep. For existing summaries, choose the files you need with `compare`.

```bash
tembench compare --baseline baseline/summary.csv --current artifacts/summary.csv \
  --threshold 5 --output artifacts/comparison.html --output-csv artifacts/comparison.csv
```

The shared grid columns must identify at most one row in each summary.
A missing point or an empty duration fails the comparison if the baseline
measured that point. When the timing source changes, TempoBench compares
the matching wall times. Both must be available for that point.

`--threshold` is a finite, non-negative percentage. With a 5% threshold,
a change from 100 to 105 ms passes and 105.001 ms fails. A zero baseline
has no percentage change, so the percentage cell stays blank and any
positive increase counts as a regression.

## Parallel Execution

By default, benchmarks run sequentially (`workers: 1`) for the most accurate
timing. When wall-clock precision is less critical and throughput matters,
use multiple workers to run grid points concurrently:

```bash
# CLI flag (overrides config)
tembench run --config bench.yaml -j 4

# Or set in YAML
limits:
  workers: 4
```

> **Note:** Parallel runs share CPU and memory bandwidth, so individual timings
> may show more variance than sequential runs. Use `-j 1` (default) for
> publication-quality measurements; use `-j N` for rapid iteration and CI.

On Linux, parallel runs from Python scripts start fresh workers to avoid
inheriting locks held by other threads. If you call `run_benchmarks` from a
script with multiple workers, put that call under `if __name__ == "__main__":`.
The CLI handles worker startup automatically.

In sequential mode, `prune_on_timeout` and `pin_cpu` work as expected.
In parallel mode, CPU pinning is disabled, and pruning only skips the remaining
repeats of the grid point that timed out: larger inputs are not pruned, since
grid points are dispatched independently.

## Artifacts

The default directory is `artifacts/`. Use `pipeline --out-dir` to relocate the whole bundle, or `run --out-dir` to relocate the raw results and provenance for individual commands.

| File              | Format | Contents                                      |
|-------------------|--------|-----------------------------------------------|
| `manifest.json` | JSON | Pipeline outcome, settings, counts, filenames, byte sizes and SHA-256 digests |
| `comparison.*` | HTML, CSV, JSON, Markdown, JUnit XML | Baseline verdicts and diagnostic details |
| `runs.jsonl`      | JSONL  | One JSON object per trial (status, wall_ms, reported_ms, peak_rss_mb, metric, stdout/stderr tails; attempts when retried) |
| `provenance.json` | JSON   | Seed, worker count, CLI invocation, working directory, and the benchmark machine's platform/CPU/memory |
| `summary.csv`     | CSV    | Median/mean/p10/p90 per grid point, for both the canonical (`time_ms_*`) and wall-clock (`wall_ms_*`) durations |
| `runtime.html`    | HTML   | Vega-Lite runtime chart with complexity overlay |
| `fits.csv`        | CSV    | Best-fit model, runner-up and margin, exponent CI, coefficients, residuals, and confidence with its caveats per series |
| `report.html`     | HTML   | Complexity cards, run overview, chart, fits, results, and system information. Add `--offline` for a self-contained file. |

## Complexity Fitting

Candidate models: **O(1)**, **O(log n)**, **O(√n)**, **O(n)**, **O(n log n)**, **O(n²)**, **O(n³)**, **O(2ⁿ)**, **O(n² 2ⁿ)**. The two
exponential classes are only considered when the largest input is at most 64:
nothing exponential finishes far beyond that.

Every class is fitted as `T(n) = C·f(n) + baseline`. The baseline is the
constant overhead. It may dip below zero by at most a quarter of the smallest
reading, enough to absorb a cost per element that rises a little with n (small
inputs staying in cache), but not enough for a slower class to pass for a
faster one: `C·n − b` imitates `n log n` over a finite range.

1. **Constant detection** — the series is `O(1)` when max/min stays within 1.15×,
   or within 1.5× with no monotone trend; one outlying reading may be discarded
   for this test, but never the one at the largest input size.
2. **Log-log slope fallback** — two points, or three spanning less than 5× in
   duration, cannot support a model comparison; the empirical exponent picks
   the class.
3. **Relative-error fits** — otherwise every class is fitted by least squares on
   *relative* error (weights 1/y²), so a sweep spanning several decades is fitted
   at its small sizes as well as its large ones, and ranked by the AIC of those
   same residuals. Lowest AIC wins.
4. **Tail check** — among classes within ΔAIC 2 of the winner, which the data
   cannot tell apart, step down to the simpler one when the growth between the
   two largest sizes, net of the fitted baseline, is closer to it. A class the
   data clearly rejects is never chosen.
5. **Confidence assessment** — rate how well the measurements support the chosen class; see [Fit Confidence](#fit-confidence).
   The empirical exponent and its bootstrap interval are measured net of the
   fitted baseline, so they describe the work: O(n²) plus startup measures
   n^2.0, not the n^0.5 its raw log-log slope shows.

The selected fit is scaled up by the smallest factor that makes it a proper **upper bound** — the fit line sits at or above every observed data point, as Big-O semantics require, while staying as tight at small n as at large. The plot labels each curve with its Big-O class and shows the bound formula in its tooltip. Use `--complexity-strategy strict` to surface an empirical exponent band like `O(n^1.08±0.07)` when the confidence interval overlaps a neighboring class boundary.

```bash
tembench plot --summary artifacts/summary.csv --export-fits artifacts/fits.csv
tembench plot --summary artifacts/summary.csv --complexity-strategy strict
tembench plot --summary artifacts/summary.csv --no-fit      # disable overlay
tembench plot --summary artifacts/summary.csv --out-html -  # Vega-Lite JSON to stdout
```

`plot` prints the fitted class, its upper bound, and its confidence for every
series, so the headline result is visible without opening the HTML.

## Configuration Reference

Use unique YAML keys and benchmark names. The supported top-level keys are
`benchmarks`, `grid`, `limits`, and `pin_cpu`. Grid values must be finite numbers
or strings. Quote names or values like `"on"`, `"off"`, `"true"`, and `"null"`
so YAML preserves them as text. `validate --no-probe` checks the configuration
and command expansion without running a build or benchmark.

```yaml
benchmarks:
  - name: my_benchmark          # identifier for this benchmark
    cmd: "my_program --size {n}" # command template; {keys} are expanded from grid
                                 # {python} is built in: this interpreter's path
    build: "make release"        # optional build step, run through the shell once
                                 # before trials; if it fails, that benchmark's
                                 # trials are recorded as errors and the run exits 1
    workdir: "."                 # optional working directory
    env: { MY_VAR: "1" }        # optional environment variables

grid:
  n: [100, 1000, 10000]         # parameter grid; all combinations are swept.
                                # Values are numbers or strings; names used by
                                # trial records (status, cmd, metric, …) are
                                # reserved

limits:
  timeout_sec: 30               # per-trial timeout (SIGTERM to the process
                                # group, then SIGKILL)
  warmups: 1                    # discarded warm-up runs per grid point
  repeats: 3                    # measured repetitions per grid point
  rss_poll_interval_sec: 0.01   # RSS sampling cadence; does not affect timing
  workers: 1                    # parallel workers (1 = sequential, default)
  prune_on_timeout: false       # after a timeout, skip that point's remaining
                                # repeats and larger growth_key values for that
                                # series only (other grid axes unaffected)
  shuffle: true                 # randomize sweep order to reduce drift
  growth_key: "n"               # grid key treated as the input size
  metric: auto                  # auto | wall | reported — see "Measuring the work"

pin_cpu: 0                      # optional: run the benchmark on this core alone
                                # (Linux, sequential only); TempoBench keeps
                                # its own threads off it
```

### Commands

`cmd` is split into arguments and run directly, **without a shell**, so pipes,
redirects, `&&` and `$VARS` are passed to the program as literal text. Each
grid value is substituted as exactly one argument, quoted as needed, so
`"two words"` or `"it's"` arrive intact. Format specs still apply (`{n:06d}`),
and `{key:raw}` inserts a value verbatim, for a grid axis that holds whole
command lines.

When a benchmark does need a shell, run one explicitly and pass grid values as
positional arguments, which is safe for any value:

```yaml
cmd: "sh -c 'seq \"$1\" | sort -n > /dev/null' sh {n}"
```

`--retries N` re-runs a failed repetition up to N more times. Only the final
attempt is recorded (with an `attempts` count), so a flaky trial that
eventually passes counts as successful; the run summary notes how many needed
a retry. Processes a benchmark leaves running in the background are killed
when it exits (POSIX).

Peak memory is the child's own high-water mark as the OS tracks it (so a
brief spike between samples is not missed) plus, for commands that spawn
several processes, a sample of the whole tree every 0.1 s that counts pages
shared between processes once. A trial with no reading at all has no
`peak_rss_mb` rather than `0`.

## Contributing

The [contributor guide](CONTRIBUTING.md) links to beginner-friendly issues, shows how to set up a local run and maps each part of the codebase to its focused tests.

## License

[MIT](LICENSE)
