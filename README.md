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

### Prototype status

The offline example and module tests work independently of the model.
The current end-to-end repair path stops during `FixReport` initialization
because the required `success` argument is missing. The retry guard can also
compare a candidate with itself and stop early.

> **Use a disposable Git clone for repair experiments.** Candidate evaluation
> runs `git reset --hard HEAD`, including when `--no-apply` skips the final
> write. A subdirectory can share its parent repository's working tree.
> The demo and benchmark use a fixture inside this checkout.

## Configuration

[config/default.yaml](config/default.yaml) defines model settings, graph
depth, candidate count, test commands and scoring weights. Use `--config` to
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
`test_growth_rate_quarter`. The [benchmark script](eval/benchmark.py) uses
this single example with file and symbol hints. A repository-level repair
rate has yet to be measured.

## License

[MIT](LICENSE)
