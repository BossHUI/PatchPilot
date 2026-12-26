"""Command-line entry point for PatchPilot."""
from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import List, Optional

import click

try:
    from rich.console import Console
    from rich.panel import Panel
except Exception:  # pragma: no cover
    Console = None  # type: ignore

from .agent import FixAgent
from .utils.config import load_config


def _print_report(agent: FixAgent, report, output_patch: Optional[str]) -> None:
    patch = report.best_patch or report.prediction
    if output_patch and patch:
        try:
            Path(output_patch).write_bytes(patch.diff.encode("utf-8"))
        except OSError as exc:
            raise click.ClickException(f"Patch export failed: {exc}") from exc
    if Console is None:  # pragma: no cover
        print(report.summary())
        return
    console = Console()
    console.rule("[bold]PatchPilot[/bold]")
    console.print(report.summary())
    if patch:
        console.print(
            f"Changed files: {', '.join(patch.changed_files) or 'none'}"
        )
        console.print(
            f"Tokens used: {agent.llm.usage.total_tokens} "
            f"(prompt {agent.llm.usage.prompt_tokens}, "
            f"completion {agent.llm.usage.completion_tokens})"
        )
        if output_patch:
            console.print(f"Patch written to [cyan]{output_patch}[/cyan]")
        console.print(
            Panel(patch.diff, title="unified diff", border_style="dim")
        )


@click.command(context_settings=dict(help_option_names=["-h", "--help"]))
@click.option("--repo", required=True, type=click.Path(exists=True), help="Path to the code repository.")
@click.option("--issue", type=click.Path(exists=True), help="Text file containing the bug report.")
@click.option("--issue-text", default=None, help="Inline bug report text.")
@click.option("--hint-file", "hint_files", multiple=True, help="File likely involved (repeatable).")
@click.option("--hint-symbol", "hint_symbols", multiple=True, help="Function likely at fault (repeatable).")
@click.option("--config", "config_path", type=click.Path(exists=True), help="Override config YAML.")
@click.option("--locate-only", is_flag=True, help="Print ranked source windows without running tests or a model.")
@click.option("--localizer", type=click.Choice(["heuristic", "lexical", "fixed", "graph"]), help="Retrieval strategy.")
@click.option("--context-tokens", type=click.IntRange(min=1), help="Source context token budget.")
@click.option("--max-calls", type=click.IntRange(min=1), help="Cap model requests including retries and localization.")
@click.option("--edit-format", type=click.Choice(["local", "full"]), help="Model output protocol.")
@click.option("--retry-policy", type=click.Choice(["independent", "feedback", "relocate"]),
              help="Retry with independent samples, fixed context or adaptive retrieval.")
@click.option("--save-patch", type=click.Path(), help="Write the winning patch to this path.")
@click.option("--no-apply", is_flag=True, help="Evaluate in disposable copies and skip the final write.")
@click.option("--predict", is_flag=True, help="Export an unverified prediction for independent grading.")
def main(
    repo: str,
    issue: Optional[str],
    issue_text: Optional[str],
    hint_files: tuple,
    hint_symbols: tuple,
    config_path: Optional[str],
    save_patch: Optional[str],
    edit_format: Optional[str],
    retry_policy: Optional[str],
    localizer: Optional[str],
    locate_only: bool,
    context_tokens: Optional[int],
    max_calls: Optional[int],
    no_apply: bool,
    predict: bool,
) -> None:
    """Autonomously localize and fix a bug in a git repository."""
    if issue:
        issue_text = Path(issue).read_text(encoding="utf-8")
    if not issue_text:
        click.echo("Provide --issue FILE or --issue-text.", err=True)
        sys.exit(2)

    cfg = load_config(config_path)
    if edit_format:
        cfg["agent"]["edit_format"] = edit_format
    if retry_policy:
        cfg["agent"]["retry_policy"] = retry_policy
    if localizer:
        cfg["indexer"]["strategy"] = localizer
    if context_tokens:
        cfg["agent"]["context_tokens"] = context_tokens
    if max_calls is not None:
        cfg["agent"]["max_calls"] = max_calls
    if predict:
        cfg["agent"]["prediction_only"] = True
    if locate_only:
        cfg["llm"]["offline"] = True
        result = FixAgent(repo, cfg).locate(issue_text, hint_files, hint_symbols)
        click.echo(json.dumps(dict(files=result.file_ranking or result.relevant_files,
                                   retrieval=result.retrieval, context=result.context_text,
                                   notes=result.notes), ensure_ascii=False))
        return
    agent = FixAgent(repo, cfg)
    report = agent.fix(
        issue_text,
        hint_files=list(hint_files) or None,
        hint_symbols=list(hint_symbols) or None,
        apply=not no_apply,
    )
    _print_report(agent, report, save_patch)
    sys.exit(0 if report.success or (report.prediction and save_patch) else 1)


if __name__ == "__main__":
    main()
