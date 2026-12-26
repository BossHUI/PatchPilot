# PatchPilot

PatchPilot is an experimental coding agent for Python repositories. It uses a
call graph to find code related to a bug report, asks an OpenAI-compatible
model for candidate edits, and runs pytest to evaluate the resulting patches.

[Quick start](#quick-start) · [Repair workflow](#repair-workflow) · [Configuration](#configuration) · [Tests](#tests)

## Quick start

Use a fresh Python 3.11 virtual environment with Git available on your PATH.
Install from the checkout so the default configuration is available.

```bash
git clone https://github.com/BossHUI/PatchPilot.git
cd PatchPilot
python -m pip install -e ".[dev]"
patchpilot --help
```

### Trace a bug offline

The bundled calculator reports 50% growth when a value doubles from 50 to
100. Start with the function named in the report and inspect its callers and
dependencies. Run this example from the repository root without an API key.

```python
from pathlib import Path

from patchpilot.indexer.ast_parser import ASTParser
from patchpilot.indexer.call_graph import CallGraph
from patchpilot.indexer.symbol_index import SymbolIndex

repo = Path("tests/fixtures/sample_repo")
parser = ASTParser()
files = parser.parse_repository(repo)
index = SymbolIndex.build(repo, parser, files)
graph = CallGraph(index)
for file in files:
    graph.add_extraction(file)

target = index.find_by_name("growth_rate")[0]
print(target.snippet(repo))
print("Called by:", sorted(graph.callers(target.qualname)))
print("Calls:", sorted(graph.callees(target.qualname)))
```

The graph connects `growth_rate` to two failing tests and the `safe_divide`
helper. The function passes the new value as the denominator. Percentage
growth should use the original value.

## Repair workflow

| Stage | Implementation |
| --- | --- |
| Index | [Python AST and NetworkX](src/patchpilot/indexer/) capture definitions, source ranges and approximate call relationships. |
| Localize | [BugLocalizer](src/patchpilot/planner/localizer.py) combines issue identifiers, traceback frames and optional hints with nearby callers and callees. |
| Generate | [PatchGenerator](src/patchpilot/planner/patch_gen.py) samples candidate file edits in parallel and converts them to unified diffs. |
| Evaluate | [ImpactAnalyzer](src/patchpilot/safety/impact.py) selects related tests. [TestRunner](src/patchpilot/runner/test_runner.py) runs pytest and captures failures. |
| Refine | [FixAgent](src/patchpilot/agent.py) ranks candidates by test results, diff size and file count. Failure summaries provide context for subsequent attempts. |

### Verify and export a fix

Run from a repository root with a committed HEAD. The sample gets its own
temporary Git baseline. Each pytest run uses a separate copy. Local runs
execute repository code with the permissions of your Python process.

```bash
patchpilot --repo tests/fixtures/sample_repo --issue-text "growth_rate(50, 100) should be 100" --no-apply --save-patch fix.patch
```

The baseline records failing tests. Related tests screen candidates before
a full run checks the original test IDs and skips. Among verified candidates
in the first successful round, fewer files win, then fewer diff lines, then
generation order. The report distinguishes visible_passed, applied and
resolved. Independent grading owns resolved, which starts as null.

Local edits are excluded from evaluation. Delivery requires a clean original
workspace, the pinned HEAD and a successful git apply --check. If delivery
fails the CLI exits with an error and still exports the winner when requested.
Use --predict --save-patch prediction.patch for tasks without visible failures.
This mode checks patch applicability and leaves grading to an external evaluator.

For Docker, build the test image once with
`docker build -f Dockerfile.tests -t patchpilot-tests:local .` and enable
runner.use_docker. For other targets, prepare their dependencies in the
configured image before execution. Test containers run offline with CPU,
memory, process and time limits.

## Configuration

[config/default.yaml](config/default.yaml) defines model settings, graph
depth, candidate count, pytest options and execution limits. Use `--config` to
select another complete YAML file. Environment variables override model
settings.

| Variable | Purpose |
| --- | --- |
| `LLM_API_KEY` | API credential for the model provider |
| `LLM_BASE_URL` | Optional OpenAI-compatible endpoint |
| `LLM_MODEL` | Model used for localization fallback and patch generation |
| `LLM_SMALL_MODEL` | Optional model for the client's lightweight chat method |

Run `patchpilot --help` for issue input, file and symbol hints, and patch
export options.

## Tests

Run the project suite from the repository root.

```bash
python -m pytest -q
```

Run the intentionally broken calculator separately to reproduce the defect.

```bash
python -m pytest tests/fixtures/sample_repo/tests -q
```

Expect three passes and two failures, `test_growth_rate_doubles` and
`test_growth_rate_quarter`. This fixture is reserved for smoke tests.

## Reproducible experiments

Run the five controlled offline tasks and replay their traces from the repository root.

```bash
python eval/benchmark.py --suite micro
python eval/benchmark.py --replay eval/results/micro
```

The offline rule-based transport passed visible checks on 4/5 cases and
independent grading on 2/5. The [experiment guide](eval/README.md) includes
the per-task results, grader controls and instructions for the
[frozen SWE-bench Lite splits](eval/manifests/lite.json). All five pilot
snapshots passed static preprocessing. Docker was unavailable, so no
SWE-bench repair rate was measured.

## License

[MIT](LICENSE)
