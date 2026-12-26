# PatchPilot

PatchPilot is an experimental coding agent for Python repositories. It uses a
call graph to find code related to a bug report, asks an OpenAI-compatible
model for candidate edits, and runs pytest to evaluate the resulting patches.

[Quick start](#quick-start) · [Trace a bug offline](#trace-a-bug-offline) · [Repair workflow](#repair-workflow) · [Configuration](#configuration)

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

Run this command in the checkout to inspect the code used to enforce token budgets.
It reads the committed Git revision, prints ranked source ranges as JSON and
skips model calls, test execution and edits.

```bash
patchpilot --repo . --issue-text "BudgetExceeded during token reservation" --locate-only --localizer fixed --context-tokens 4096
```

Use `--localizer heuristic` for identifier matches and call neighborhoods.
`lexical` fuses path and identifier matches, traceback locations and BM25,
then ranks definitions in the top files. `fixed` also includes nearby
callers and callees. `graph` uses confidence-weighted random walks in both
directions. The latter three strategies preserve the first edit window,
merge overlapping lines and select additional context by relevance per token.

## Repair workflow

| Stage | Implementation |
| --- | --- |
| Index | [Python AST and NetworkX](src/patchpilot/indexer/) capture definitions, source ranges and approximate call relationships. |
| Localize | [BugLocalizer](src/patchpilot/planner/localizer.py) combines issue identifiers, traceback frames and optional hints with nearby callers and callees. |
| Generate | [PatchGenerator](src/patchpilot/planner/patch_gen.py) samples candidate file edits in parallel and converts them to unified diffs. |
| Evaluate | [ImpactAnalyzer](src/patchpilot/safety/impact.py) selects related tests. [TestRunner](src/patchpilot/runner/test_runner.py) runs pytest and captures failures. |
| Refine | [RetryState](src/patchpilot/planner/feedback.py) uses failure evidence to revise the patch or revisit localization. [Selection](src/patchpilot/planner/selection.py) ranks verified fixes. |

### Control edits and retries

The default configuration requests local edits (`--edit-format local`). A
model response can contain several edits across files.

```json
{"edits":[{"path":"src/fees.py","search":"return price - fee","replace":"return price + fee"}]}
```

Each search must match exactly once in the original file. Missing, ambiguous
or overlapping blocks invalidate the whole candidate. Identical resulting
files are deduplicated across attempts. Use `--edit-format full` to request
complete files instead.

| Retry policy | What the next attempt receives |
| --- | --- |
| `--retry-policy independent` | The original issue and code context. |
| `--retry-policy feedback` | The same location plus the previous diff, assertion changes, new frames and attempted lines. |
| `--retry-policy relocate` (default) | The same feedback, with fresh retrieval after two consecutive matching failures. Previously tried locations receive less weight. |

Both feedback policies allow one anchor correction when a batch yields no
usable edits. All edits start from the pinned revision. A regression after
the original failures clear adds caller constraints to the next attempt.
In Python, inspect `FixReport.candidate_counts` for generation outcomes,
`events` for retry decisions and `pool` for immutable candidate records
containing only visible evidence.

Use `--max-calls 4` to allow up to four model requests per issue. Localization
fallback, parallel candidates and transport retries share this limit. Failed
requests count too. The default `agent.max_calls: null` leaves the existing
token and iteration limits in control. For one candidate per round, set
`agent.num_candidates: 1`. Each request event records a SHA-256 digest of its
serialized messages in `prompt_hash` so you can compare inputs across attempts.

### Verify and export a fix

Run against a repository with a committed HEAD. Each pytest run uses a separate copy. Local runs
execute repository code with the permissions of your Python process.

```bash
patchpilot --repo ./your-repository --issue ./issue.txt --localizer lexical --no-apply --save-patch fix.patch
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
select another complete YAML file. Set `indexer.include_low_confidence` to
include uncertain call edges. The context budget uses a UTF-8 estimate by
default. For tokenizer-based accounting run `python -m pip install -e ".[tokenizer]"`,
cache the vocabulary with `python -c "import tiktoken; tiktoken.get_encoding('o200k_base')"`
and set `indexer.token_encoding` to `o200k_base`. Environment variables override model
settings.

| Variable | Purpose |
| --- | --- |
| `LLM_API_KEY` | API credential for the model provider |
| `LLM_BASE_URL` | Optional OpenAI-compatible endpoint |
| `LLM_MODEL` | Model used for localization fallback and patch generation |
| `LLM_SMALL_MODEL` | Optional model for the client's lightweight chat method |

Run `patchpilot --help` for issue input, file and symbol hints, and patch
export options.

## License

[MIT](LICENSE)
