"""One-command CLI entrypoint for benchmarking, tournament evaluation, and live UI."""

from __future__ import annotations

import json
from pathlib import Path

import click
from rich.console import Console
from rich.panel import Panel
from rich.table import Table

from src.simulation.replay import HistoricalReplayArena, load_l2_csv, write_sample_l2_csv
from src.simulation.scenarios import SCENARIOS
from src.tournament.arena import TournamentArena, run_full_benchmark_suite

console = Console()


def _print_overall_table(report: dict[str, object]) -> None:
    table = Table(
        title="Yubi Market-Making Challenge — Overall Aggregate Leaderboard",
        show_header=True,
        header_style="bold cyan",
    )
    table.add_column("Rank", justify="right", style="bold")
    table.add_column("Agent", style="bold white")
    table.add_column("Total PnL ($)", justify="right")
    table.add_column("Mean Sharpe", justify="right")
    table.add_column("5-Step Markout", justify="right")
    table.add_column("Wins", justify="right")

    standings = report["overall_leaderboard"]
    assert isinstance(standings, list)
    for idx, row in enumerate(standings, start=1):
        pnl = float(row["total_pnl_dollars"])
        pnl_str = f"[green]+{pnl:,.2f}[/green]" if pnl >= 0 else f"[red]{pnl:,.2f}[/red]"
        mo = float(row["mean_markout_5_ticks"])
        mo_str = f"[green]+{mo:.3f}[/green]" if mo >= 0 else f"[red]{mo:.3f}[/red]"
        style = "bold yellow" if row["agent_id"] == "aamm" else ""
        table.add_row(
            str(idx),
            f"[{style}]{row['display_name']}[/{style}]" if style else str(row["display_name"]),
            pnl_str,
            f"{float(row['mean_sharpe']):.2f}",
            mo_str,
            f"{row['scenario_wins']}/{row['rounds_played']}",
        )
    console.print(table)


def _print_scenario_table(sc: dict[str, object]) -> None:
    table = Table(
        title=f"Scenario: {sc['scenario_title']} ({sc['num_steps']} steps | {sc['duration_ms']} ms)",
        show_header=True,
        header_style="bold blue",
    )
    table.add_column("Rank", justify="right")
    table.add_column("Agent")
    table.add_column("PnL ($)", justify="right")
    table.add_column("Sharpe", justify="right")
    table.add_column("Max DD ($)", justify="right")
    table.add_column("Fills", justify="right")
    table.add_column("Max |Q|", justify="right")
    table.add_column("Markout-5", justify="right")
    table.add_column("p99 (us)", justify="right")

    lb = sc["leaderboard"]
    assert isinstance(lb, list)
    for idx, m in enumerate(lb, start=1):
        pnl = float(m["total_pnl_dollars"])
        pnl_str = f"[green]+{pnl:,.2f}[/green]" if pnl >= 0 else f"[red]{pnl:,.2f}[/red]"
        table.add_row(
            str(idx),
            str(m["display_name"]),
            pnl_str,
            f"{float(m['sharpe_ratio']):.2f}",
            f"{float(m['max_drawdown_dollars']):,.2f}",
            str(m["fill_count"]),
            str(m["max_abs_inventory"]),
            f"{float(m['avg_markout_5_ticks']):+.3f}",
            f"{float(m['p99_latency_us']):.1f}",
        )
    console.print(table)


@click.group()
def cli() -> None:
    """Yubi Adversarial Market-Making Agent & Live Tournament CLI."""


@cli.command("run")
@click.option("--oos-rounds", default=4, show_default=True, help="Number of randomized out-of-sample rounds.")
@click.option(
    "--output",
    default="reports/benchmark_results.json",
    show_default=True,
    help="Path to write JSON benchmark report.",
)
def run_cmd(oos_rounds: int, output: str) -> None:
    """Run full head-to-head adversarial tournament & invariant verification."""
    console.print(
        Panel.fit(
            "[bold cyan]Yubi Engineering Challenge — Problem 3: Adversarial Market-Making Agent[/bold cyan]\n"
            "Running multi-regime adversarial benchmarks, head-to-head Bonus Track tournament, and invariant checks...",
            border_style="cyan",
        )
    )
    report = run_full_benchmark_suite(
        include_oos_random=oos_rounds,
        export_path=Path(output),
    )

    scenarios = report["scenarios"]
    assert isinstance(scenarios, list)
    for sc in scenarios[:6]:
        _print_scenario_table(sc)

    _print_overall_table(report)
    console.print(
        f"[bold green]All invariants verified:[/bold green] {report['all_invariants_verified']} | "
        f"[bold]Scenarios executed:[/bold] {report['total_scenarios']} | "
        f"[bold]Report saved:[/bold] {output}"
    )


@cli.command("benchmark")
@click.option("--scenario", default="mixed_adversarial_live", type=click.Choice(list(SCENARIOS.keys())))
def benchmark_cmd(scenario: str) -> None:
    """Run a single tournament scenario and print detailed metrics."""
    arena = TournamentArena(scenario=SCENARIOS[scenario], audit_every_step=True)
    res = arena.run()
    _print_scenario_table(res.to_dict())
    console.print(json.dumps(res.to_dict(), indent=2))


@cli.command("serve")
@click.option("--host", default="127.0.0.1", show_default=True)
@click.option("--port", default=8000, show_default=True, type=int)
def serve_cmd(host: str, port: int) -> None:
    """Launch the Live Tournament Leaderboard & Microstructure Telemetry Web UI."""
    import uvicorn

    from src.ui.server import create_app

    console.print(
        Panel.fit(
            f"[bold green]Launching Yubi Live Market-Making Tournament UI[/bold green]\n"
            f"Open [bold cyan]http://{host}:{port}[/bold cyan] in your browser.",
            border_style="green",
        )
    )
    uvicorn.run(create_app(), host=host, port=port, log_level="info")


@cli.command("replay")
@click.option("--csv-path", default="reports/sample_l2.csv", show_default=True, help="Path to L2 CSV file.")
@click.option("--generate-sample", is_flag=True, help="Generate a sample L2 CSV if missing.")
def replay_cmd(csv_path: str, generate_sample: bool) -> None:
    """Replay historical L2 CSV market data against competing market makers."""
    path = Path(csv_path)
    if generate_sample or not path.exists():
        write_sample_l2_csv(path)
        console.print(f"[cyan]Generated sample L2 CSV dataset:[/cyan] {path}")
    records = load_l2_csv(path)
    res = HistoricalReplayArena(records=records, dataset_name=path.stem).run()
    _print_scenario_table(res.to_dict())


@cli.command("connect")
@click.option("--url", required=True, help="Remote Bonus Track WebSocket tournament URL.")
@click.option("--token", default=None, help="Optional Bearer authentication token.")
@click.option("--max-steps", default=None, type=int, help="Optional step cap.")
def connect_cmd(url: str, token: str | None, max_steps: int | None) -> None:
    """Connect AAMM to a remote WebSocket tournament exchange."""
    import asyncio

    from src.tournament.external_adapter import ExternalTournamentClient

    client = ExternalTournamentClient()
    steps = asyncio.run(client.connect_and_trade(ws_url=url, auth_token=token, max_steps=max_steps))
    console.print(f"[green]Completed remote tournament session ({steps} steps quoted).[/green]")


if __name__ == "__main__":
    cli()

