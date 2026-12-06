"""Command-line export and SQL queries for local active-region archives."""

from __future__ import annotations

from pathlib import Path

import click
import duckdb

from ar_tracker.storage.archive import connect_archive, export_archive


@click.group()
def main() -> None:
    """Store and query active-region DAGs locally without a database server."""


@main.command("export")
@click.option(
    "--tracking",
    type=click.Path(exists=True, file_okay=False, path_type=Path),
    multiple=True,
    required=True,
)
@click.option("--archive", type=click.Path(file_okay=False, path_type=Path), required=True)
@click.option("--run-id", required=True, help="New immutable snapshot name.")
@click.option(
    "--association",
    type=click.Path(exists=True, file_okay=False, path_type=Path),
    help="Independent NOAA association directory for one tracking source.",
)
def export_command(
    tracking: tuple[Path, ...],
    archive: Path,
    run_id: str,
    association: Path | None,
) -> None:
    """Import completed visible-disk tracking runs."""
    try:
        destination = export_archive(
            list(tracking), archive, run_id, association=association,
        )
    except (OSError, ValueError, KeyError, duckdb.Error) as error:
        raise click.ClickException(str(error)) from error
    click.echo(f"Saved archive snapshot: {destination}")


@main.command("query")
@click.option(
    "--archive",
    type=click.Path(exists=True, file_okay=False, path_type=Path),
    required=True,
)
@click.argument("sql")
def query_command(archive: Path, sql: str) -> None:
    """Run one SELECT query and write its result as CSV to stdout."""
    try:
        with connect_archive(archive) as connection:
            statements = connection.extract_statements(sql)
            if (
                len(statements) != 1
                or statements[0].type != duckdb.StatementType.SELECT
            ):
                raise ValueError("Provide exactly one SELECT query.")
            result = connection.execute(sql).fetchdf()
        click.echo(result.to_csv(index=False), nl=False)
    except (OSError, ValueError, KeyError, duckdb.Error) as error:
        raise click.ClickException(str(error)) from error


if __name__ == "__main__":
    main()
