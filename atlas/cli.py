"""The `atlas` command line, built with Typer.

    atlas run --config configs/hello.yaml --set seed=3 --set llm.temperature=0.5

pyproject.toml registers this module's `app` as the console script "atlas", so after
`uv sync` the command is available as `uv run atlas ...` (or `make run CONFIG=...`).
"""

# Read type hints lazily: allows `list[str] | None` everywhere.
from __future__ import annotations

from pathlib import Path
from typing import Annotated

import typer

from atlas.config import load_config
from atlas.tracking import log_metrics, start_run

# The app: Typer turns each decorated function into a subcommand, its type-hinted
# parameters into options, and its docstring into the --help text.
app = typer.Typer(help="Atlas experiments.", no_args_is_help=True)


@app.callback()
def main() -> None:
    """Atlas experiments."""
    # With only one command, Typer would make `atlas` itself that command (no "run" word).
    # Declaring a callback keeps `atlas run ...` as a subcommand, so more can be added later.


@app.command()
def run(
    # Annotated[type, typer.Option(...)] = the type check plus the option's settings.
    # exists/dir_okay: Typer checks the file is there and prints a readable error if not.
    config: Annotated[
        Path,
        typer.Option("--config", "-c", exists=True, dir_okay=False, help="Experiment YAML."),
    ],
    # --set may be repeated; each one becomes an item in the list (None when not given).
    overrides: Annotated[
        list[str] | None,
        typer.Option("--set", help="Override a config value, e.g. --set llm.temperature=0.5."),
    ] = None,
) -> None:
    """Run one experiment: load the config, open an MLflow run, log hello=1, print the run id."""
    try:
        cfg = load_config(config, overrides or [])
    # ValueError covers bad YAML/overrides and pydantic's ValidationError (a ValueError subclass).
    except ValueError as exc:
        typer.echo(f"Error: invalid config {config}: {exc}", err=True)  # err=True -> stderr
        raise typer.Exit(code=1) from exc  # non-zero exit tells shells and CI it failed

    try:
        with start_run(cfg) as active:
            log_metrics({"hello": 1.0})  # placeholder metric until Stage 1 calls an LLM
    except KeyError as exc:  # e.g. prompt_id names a prompt that doesn't exist
        typer.echo(f"Error: {exc.args[0]}", err=True)
        raise typer.Exit(code=1) from exc

    # The 32-hex-character MLflow run id: find the run in the UI or with MlflowClient.get_run.
    typer.echo(f"run_id: {active.info.run_id}")


# Lets `python -m atlas.cli run ...` work too.
if __name__ == "__main__":
    app()
