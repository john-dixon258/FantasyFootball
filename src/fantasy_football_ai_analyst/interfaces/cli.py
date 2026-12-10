"""Command-line interface and command dispatcher."""

import argparse
import json
import sys
from collections.abc import Sequence
from importlib.resources import as_file, files
from pathlib import Path
from datetime import date

from fantasy_football_ai_analyst.analysis import (
    SORT_OPTIONS,
    add_next_opponent,
    find_players,
    resolve_team_filter,
    shortlist_players,
)
from fantasy_football_ai_analyst.answers import generate_grounded_answer
from fantasy_football_ai_analyst.data import load_fixtures, load_players
from fantasy_football_ai_analyst.evidence import prepare_evidence
from fantasy_football_ai_analyst.fpl_sync import dataset_summary, refresh_fpl_data, resolve_snapshot_paths
from fantasy_football_ai_analyst.player import POSITIONS, Player
from fantasy_football_ai_analyst.research import article_paths, load_research_corpus, retrieve
from fantasy_football_ai_analyst import semantic

# Local extensions are optional; a checkout without them keeps the core CLI usable.
try:
    from fantasy_football_ai_analyst._local import commands as local_commands
except ModuleNotFoundError as error:
    if error.name != "fantasy_football_ai_analyst._local":
        raise
    local_commands = None


PLAYER_DATA_FILE = Path("data/local/fpl-bootstrap.json")
FIXTURE_DATA_FILE = Path("data/local/fpl-fixtures.json")
KNOWLEDGE_NOTES_FILE = Path("data/local/football-notes.json")
ARTICLE_DIRECTORY = Path("data/local/club-site-news")
FANTASY_ARTICLES_FILE = Path("data/local/fpl-articles.json")
KNOWLEDGE_INDEX_DIRECTORY = semantic.INDEX_DIRECTORY

METRIC_NOTE = (
    "Pts/m = season points / current price (GBP millions). "
    "Pts/90 = season points * 90 / minutes played. "
    "xGI/90 = source expected goal involvements * 90 / minutes played.\n"
    "N/A means unavailable. These describe past performance, not predicted points; "
    "small minute samples can mislead."
)


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="fpl-analyst",
        description="Inspect and compare Fantasy Premier League player data.",
    )
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("refresh-data", help="Download, validate and activate a fresh FPL player/fixture snapshot.")
    commands.add_parser("data-status", help="Inspect snapshot freshness, gameweek and the last refresh.")
    commands.add_parser("prepare-semantic", help="Download the public embedding model once for local use.")
    commands.add_parser("index-knowledge", help="Build or update the local passage/vector index.")
    commands.add_parser("knowledge-status", help="Inspect corpus coverage and vector-index freshness.")
    demo_command = commands.add_parser(
        "demo", help="Try the bundled fictional dataset; no file or network needed."
    )
    demo_command.set_defaults(demo=True)

    search_command = commands.add_parser("search", help="Find saved articles, player news and methodology evidence.")
    search_command.add_argument("query", help="A player name, topic, or short question.")
    search_command.add_argument("--limit", type=int, default=5, help="Maximum evidence snippets (default: 5).")
    search_command.add_argument("--mode", choices=("auto", "keyword", "semantic", "hybrid"), default="auto")
    search_command.add_argument("--source", choices=("all", "articles", "fpl_news", "methodology"), default="all")
    search_command.add_argument("--scope", choices=("first_team", "all"), default="first_team")
    search_command.add_argument("--player-id", type=int)
    search_command.add_argument("--club-id", type=int)
    search_command.add_argument("--since", type=date.fromisoformat, help="Only explicitly dated evidence on/after YYYY-MM-DD.")

    for name, description in (
        ("evidence", "Preview the local statistics and sourced passages for an answer, as JSON."),
        ("answer", "Send selected evidence to the configured hosted model for a cited answer, as JSON."),
    ):
        research_command = commands.add_parser(name, help=description)
        research_command.add_argument("question", help="The question to prepare evidence for.")
        research_command.add_argument("--player-id", type=int, action="append", default=[], help="Select a player by ID; repeat for a comparison (maximum two).")
        research_command.add_argument("--limit", type=int, default=5, help="Maximum evidence passages, 1-10 (default: 5).")
        research_command.add_argument("--mode", choices=("auto", "keyword", "semantic", "hybrid"), default="auto")
        research_command.add_argument("--source", choices=("all", "articles", "fpl_news", "methodology"), default="all")
        research_command.add_argument("--scope", choices=("first_team", "all"), default="first_team")
        research_command.add_argument("--club-id", type=int)
        research_command.add_argument("--since", type=date.fromisoformat, help="Only explicitly dated evidence on/after YYYY-MM-DD.")

    if local_commands is not None:
        local_commands.register_commands(commands)

    list_command = commands.add_parser("list", help="List players in a JSON data file.")
    list_command.add_argument("--position", type=str.upper, choices=list(POSITIONS.values()))
    list_command.add_argument("--max-price", type=float, help="Maximum current price in GBP millions.")
    list_command.add_argument("--min-minutes", type=int, default=0, help="Minimum minutes played.")
    list_command.add_argument("--sort", choices=SORT_OPTIONS, default="points")
    list_command.add_argument("--limit", type=int, help="Show at most this many players.")
    list_command.add_argument("--team", type=str, help="Filter by team name (case-insensitive); unrecognized names skip this filter.")
    list_command.add_argument("--availability", choices=("available", "flagged", "unknown"), help="Filter by the status in the FPL snapshot.")

    compare_command = commands.add_parser(
        "compare", help="Compare two players' statistics and observed value."
    )
    compare_command.add_argument(
        "player_names",
        nargs=2,
        metavar=("PLAYER_ONE", "PLAYER_TWO"),
        help="Two full player names (case-insensitive) or numeric player IDs.",
    )

    for command in (list_command, compare_command):
        command.add_argument(
            "--demo", action="store_true", help="Use bundled fictional players instead of local data."
        )

    return parser


def _format_players(players: Sequence[Player]) -> str:
    if not players:
        return "No players found."

    name_width = max(20, max(len(player.name) for player in players))
    rows = [
        f"{'ID':>5}  {'PLAYER':<{name_width}} {'POS':<4} {'GBP m':>7} "
        f"{'POINTS':>7} {'MINUTES':>8} {'Pts/m':>7} {'Pts/90':>7} "
        f"{'FORM':>7} {'xGI/90':>7} {'TEAM':>20} {'STATUS':>8} {'CHANCE':>7} {'NEXT OPPONENT':>20}"
    ]
    for player in players:
        rows.append(
            f"{_format_value(player.player_id):>5}  {player.name:<{name_width}} "
            f"{player.position:<4} {player.price:>7.1f} {player.total_points:>7} "
            f"{_format_value(player.minutes):>8} {_format_value(player.points_per_million):>7} "
            f"{_format_value(player.points_per_90):>7} {_format_value(player.form):>7} "
            f"{_format_value(player.expected_involvements_per_90):>7} {_format_value(player.team_name):>20} "
            f"{_format_value(player.status):>8} {_format_value(player.chance_of_playing_next_round):>7} "
            f"{_format_value(player.next_opponent):>20}"
        )
    return "\n".join(rows)


def _format_value(value: int | float | str | None) -> str:
    if value is None:
        return "N/A"
    if isinstance(value, float):
        return f"{value:.2f}"
    return str(value)


def _format_comparison(first: Player, second: Player) -> str:
    width = max(16, len(first.name), len(second.name))
    rows = [f"{'STATISTIC':<20} {first.name:>{width}} {second.name:>{width}}"]
    statistics = [
        ("Player ID", first.player_id, second.player_id),
        ("Team ID", first.team_id, second.team_id),
        ("Position", first.position, second.position),
        ("Price (GBP m)", f"{first.price:.1f}", f"{second.price:.1f}"),
        ("Total points", first.total_points, second.total_points),
        ("Minutes", first.minutes, second.minutes),
        ("Goals", first.goals, second.goals),
        ("Assists", first.assists, second.assists),
        ("Pts/m", first.points_per_million, second.points_per_million),
        ("Pts/90", first.points_per_90, second.points_per_90),
        ("Team name", first.team_name, second.team_name),
        ("Next Opponent", first.next_opponent, second.next_opponent),
        ("FPL status", first.status, second.status),
        ("FPL form", first.form, second.form),
        ("Points / game", first.points_per_game, second.points_per_game),
        ("Expected goals", first.expected_goals, second.expected_goals),
        ("Expected assists", first.expected_assists, second.expected_assists),
        ("xGI / 90", first.expected_involvements_per_90, second.expected_involvements_per_90),
        ("Next-round chance %", first.chance_of_playing_next_round, second.chance_of_playing_next_round),
    ]
    for label, first_value, second_value in statistics:
        rows.append(
            f"{label:<20} {_format_value(first_value):>{width}} "
            f"{_format_value(second_value):>{width}}"
        )
    return "\n".join(rows)


def main(argv: Sequence[str] | None = None) -> int:
    """Parse a user command, load its data, and dispatch the requested action."""
    parser = _build_parser()
    arguments = parser.parse_args(argv)

    try:
        local_handler = getattr(arguments, "local_handler", None)
        if local_handler is not None:
            return local_handler(
                arguments, player_data_file=PLAYER_DATA_FILE, fixture_data_file=FIXTURE_DATA_FILE
            )

        if arguments.command == "prepare-semantic":
            print("Preparing the local CPU embedding model. This may download model files once...", flush=True)
            report = semantic.prepare_model()
            print(f"Ready: {report['model_name']}; cache: {report['cache_directory']}")
            return 0

        if arguments.command in {"index-knowledge", "knowledge-status"}:
            players_path, _ = resolve_snapshot_paths(PLAYER_DATA_FILE, FIXTURE_DATA_FILE)
            documents, _ = load_research_corpus(players_path,
                notes_file=KNOWLEDGE_NOTES_FILE if KNOWLEDGE_NOTES_FILE.exists() else None,
                articles=article_paths(ARTICLE_DIRECTORY, FANTASY_ARTICLES_FILE))
            if arguments.command == "index-knowledge":
                print(f"Indexing {len(documents)} passages locally...", flush=True)
                report = semantic.build_index(documents, directory=KNOWLEDGE_INDEX_DIRECTORY)
            else:
                report = semantic.index_status(documents, directory=KNOWLEDGE_INDEX_DIRECTORY)
            print(json.dumps(report, indent=2))
            return 0 if report["status"] == "ready" else 1

        if arguments.command == "refresh-data":
            print("Downloading and validating FPL players and fixtures...", flush=True)
            report = refresh_fpl_data(PLAYER_DATA_FILE, FIXTURE_DATA_FILE)
            print(report["message"])
            if report["status"] == "success":
                print(f"Players: {report['player_count']}; fixtures: {report['fixture_count']}; fetched: {report['refreshed_at']}")
            elif report["error"]:
                print(f"Error: {report['error']}", file=sys.stderr)
            return 0 if report["status"] == "success" else 1

        if arguments.command == "data-status":
            summary = dataset_summary(PLAYER_DATA_FILE, FIXTURE_DATA_FILE)
            print(f"Data freshness: {summary['freshness']}")
            print(f"Players: {summary['player_count']}; fixtures: {summary['fixture_count']}")
            print(f"Fetched: {summary['fetched_at'] or 'unknown (manual export)'}")
            print(f"Current gameweek: {summary['current_gameweek']}; next: {summary['next_gameweek']}")
            print(f"Next deadline: {summary['next_deadline'] or 'unknown'}")
            for warning in summary["warnings"]:
                print(f"Warning: {warning}")
            return 0

        if arguments.command == "search":
            players_path, _ = resolve_snapshot_paths(PLAYER_DATA_FILE, FIXTURE_DATA_FILE)
            documents, catalog = load_research_corpus(
                players_path,
                notes_file=KNOWLEDGE_NOTES_FILE if KNOWLEDGE_NOTES_FILE.exists() else None,
                articles=article_paths(ARTICLE_DIRECTORY, FANTASY_ARTICLES_FILE),
            )
            outcome = retrieve(documents, catalog, arguments.query, limit=arguments.limit,
                mode=arguments.mode, index_directory=KNOWLEDGE_INDEX_DIRECTORY, player_id=arguments.player_id,
                club_id=arguments.club_id, since=arguments.since, source=arguments.source, scope=arguments.scope)
            results = outcome["results"]
            print(f"SAVED EVIDENCE: {outcome['retrieval_method']}; not an LLM answer or live availability check.\n")
            if not results:
                print("Insufficient evidence. No matching saved notes were found.")
            for index, result in enumerate(results, start=1):
                timestamp = result.get("news_added") or result.get("published_at") or "unknown"
                print(f"[{index}] {result['title']}")
                print(result["text"])
                print(f"Source: {result['source_name']} | Note/publication date: {timestamp}")
                print(f"Location: {result.get('source_url') or result.get('source_file')}")
                print(f"Matched words: {', '.join(result['matched_words'])}\n")
            for warning in outcome["warnings"]:
                print(f"Warning: {warning}")
            return 0

        if arguments.command in {"evidence", "answer"}:
            bundle = prepare_evidence(
                arguments.question,
                players_file=PLAYER_DATA_FILE,
                fixtures_file=FIXTURE_DATA_FILE,
                notes_file=KNOWLEDGE_NOTES_FILE if KNOWLEDGE_NOTES_FILE.exists() else None,
                article_files=article_paths(ARTICLE_DIRECTORY, FANTASY_ARTICLES_FILE),
                index_directory=KNOWLEDGE_INDEX_DIRECTORY,
                player_ids=arguments.player_id,
                mode=arguments.mode,
                limit=arguments.limit,
                club_id=arguments.club_id,
                since=arguments.since,
                source=arguments.source,
                scope=arguments.scope,
            )
            outcome = generate_grounded_answer(bundle) if arguments.command == "answer" else bundle
            print(json.dumps(outcome, indent=2, ensure_ascii=False))
            return 0

        if arguments.demo:
            sample = files("fantasy_football_ai_analyst").joinpath("sample_players.json")
            with as_file(sample) as data_path:
                players, team_names  = load_players(data_path)
            fixtures = []
            print("DEMO: fictional players and statistics, not current FPL data.\n")
        else:
            players_path, fixtures_path = resolve_snapshot_paths(PLAYER_DATA_FILE, FIXTURE_DATA_FILE)
            players, team_names = load_players(players_path)
            fixtures = load_fixtures(fixtures_path)

        if arguments.command == "demo":
            print(_format_players(shortlist_players(players)))
            print(f"\n{METRIC_NOTE}")
            return 0

        # This is the small input/action router: each command calls a focused function.
        if arguments.command == "list":
            team = resolve_team_filter(players, arguments.team)
            if arguments.team is not None and team is None:
                print(
                    f"Warning: team '{arguments.team}' was not found in this data; "
                    "team filter skipped.",
                    file=sys.stderr,
                )
            selected_players = shortlist_players(
                players,
                position=arguments.position,
                max_price=arguments.max_price,
                min_minutes=arguments.min_minutes,
                sort_by=arguments.sort,
                limit=arguments.limit,
                team=team,
                availability=arguments.availability,
            )
            players_with_opponents: list[Player] = []
            for player in selected_players:
                updated_player = add_next_opponent(player, fixtures, team_names)
                players_with_opponents.append(updated_player)
            print(_format_players(players_with_opponents))
            print(f"\n{METRIC_NOTE}")
            return 0

        if arguments.command == "compare":
            first, second = find_players(players, arguments.player_names)
            first = add_next_opponent(first, fixtures, team_names)
            second = add_next_opponent(second, fixtures, team_names)
            print(_format_comparison(first, second))
            print(f"\n{METRIC_NOTE}")
            return 0

        parser.error(f"Unknown command: {arguments.command}")
    except ValueError as error:
        print(f"Error: {error}", file=sys.stderr)
        return 1

    return 0
