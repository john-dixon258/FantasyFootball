"""Pure player selection and ranking, with no file access or terminal output."""

import math
from collections.abc import Sequence
from dataclasses import replace
from datetime import datetime
from fantasy_football_ai_analyst.player import POSITIONS, Player


SORT_OPTIONS = ("points", "price", "points-per-million", "points-per-90", "form", "points-per-game", "expected-involvements-per-90")


def find_players(
    players: Sequence[Player], requested_names: Sequence[str]
) -> list[Player]:
    """Match full names case-insensitively, or select by a numeric player ID.

    Raises:
        ValueError: If a name is missing from the data or is ambiguous.
    """
    selected_players: list[Player] = []

    for requested_name in requested_names:
        normalized_name = requested_name.strip().casefold()
        if normalized_name.isdecimal():
            matches = [player for player in players if player.player_id == int(normalized_name)]
        else:
            matches = [
                player for player in players if player.name.casefold() == normalized_name
            ]

        if not matches:
            raise ValueError(f"No player found matching '{requested_name}'. Use 'list' to see players.")
        if len(matches) > 1:
            ids = [str(player.player_id) for player in matches if player.player_id is not None]
            advice = (
                f"Select by player ID instead: {', '.join(ids)}."
                if len(ids) == len(matches)
                else "Add unique 'id' fields to these records, then select by ID."
            )
            raise ValueError(
                f"More than one player is named '{requested_name}'. {advice}"
            )

        selected_players.append(matches[0])

    return selected_players


def resolve_team_filter(players: Sequence[Player], team: str | None) -> str | None:
    """Return a matching normalized team name, or None to skip the team filter."""
    if team is None:
        return None
    normalized_team = team.strip().casefold()
    if not normalized_team:
        return None
    for player in players:
        if player.team_name is not None and player.team_name.casefold() == normalized_team:
            return normalized_team
    return None


def shortlist_players(
    players: Sequence[Player],
    *,
    position: str | None = None,
    max_price: float | None = None,
    min_minutes: int = 0,
    sort_by: str = "points",
    limit: int | None = None,
    team: str | None = None,
    availability: str | None = None,
) -> list[Player]:
    """Filter, then rank descending (price ascending); break ties by name and ID.

    Unknown metrics sort last. A positive minimum-minutes filter excludes players
    whose minutes are unknown. Input players are never reordered in place.
    Team names match without case sensitivity; surrounding input spaces are ignored.
    Team names absent from the full input dataset leave the team filter unapplied.
    """
    if availability not in {None, "available", "flagged", "unknown"}:
        raise ValueError("Availability must be available, flagged or unknown.")
    if position is not None:
        position = position.upper()
        if position not in POSITIONS.values():
            raise ValueError("Position must be GK, DEF, MID, or FWD.")
    if max_price is not None and (not math.isfinite(max_price) or max_price < 0):
        raise ValueError("Maximum price must be a finite, non-negative number.")
    if min_minutes < 0:
        raise ValueError("Minimum minutes cannot be negative.")
    if limit is not None and limit <= 0:
        raise ValueError("Limit must be greater than zero.")
    if sort_by not in SORT_OPTIONS:
        raise ValueError(f"Sort must be one of: {', '.join(SORT_OPTIONS)}.")
    team = resolve_team_filter(players, team)

    selected = [
        player
        for player in players
        if (position is None or player.position == position)
        and (availability is None
             or (availability == "available" and player.status == "a")
             or (availability == "flagged" and player.status not in {None, "a"})
             or (availability == "unknown" and player.status is None))
        and (max_price is None or player.price <= max_price)
        and (min_minutes == 0 or (player.minutes is not None and player.minutes >= min_minutes))
        and (
            team is None
            or (player.team_name is not None and player.team_name.casefold() == team)
        )
    ]

    def ranking_key(player: Player) -> tuple[bool, float, str, int]:
        metrics = {
            "points": player.total_points,
            "price": player.price,
            "points-per-million": player.points_per_million,
            "points-per-90": player.points_per_90,
            "form": player.form,
            "points-per-game": player.points_per_game,
            "expected-involvements-per-90": player.expected_involvements_per_90,
        }
        value = metrics[sort_by]
        if value is None:
            return (True, 0, player.name.casefold(), player.player_id or 0)
        order = value if sort_by == "price" else -value
        return (False, order, player.name.casefold(), player.player_id or 0)

    return sorted(selected, key=ranking_key)[:limit]


def upcoming_fixtures_for_team(fixtures: list[dict], team_id: int) -> list[dict]:
    upcoming = []

    for fixture in fixtures:
        if (fixture['team_h'] == team_id or fixture['team_a'] == team_id) and fixture['finished'] is not True and fixture["started"] is False:
            upcoming.append(fixture)

    return sorted(
        upcoming,
        # Undated matches follow scheduled matches. Parse dates so offsets sort correctly.
        key=lambda fixture: (
            fixture.get("kickoff_time") is None,
            datetime.fromisoformat(fixture["kickoff_time"].replace("Z", "+00:00"))
            if fixture.get("kickoff_time") is not None else None,
        ),
    )

def fixture_details(fixture: dict, team_id: int, team_names: dict[int, str]) -> dict:
    """Present a fixture from one team's perspective without changing the source."""
    is_home = fixture["team_h"] == team_id
    opponent_id = fixture["team_a"] if is_home else fixture["team_h"]
    return {"fixture_id": fixture.get("id"), "event": fixture.get("event"),
            "opponent_id": opponent_id, "opponent_name": team_names.get(opponent_id),
            "is_home": is_home, "kickoff_time": fixture.get("kickoff_time"),
            "difficulty": fixture.get("team_h_difficulty" if is_home else "team_a_difficulty")}


def add_next_opponent(player: Player, fixtures: list[dict], team_names: dict[int, str]) -> Player:
    matches = upcoming_fixtures_for_team(fixtures, player.team_id)
    opponent_name = None

    if matches:
        next_match = matches[0]

        if next_match["team_h"] == player.team_id:
            opponent_id = next_match["team_a"]
        else:
            opponent_id = next_match["team_h"]

        opponent_name = team_names.get(opponent_id)

    return replace(player, next_opponent=opponent_name,
                   upcoming_fixtures=tuple(fixture_details(match, player.team_id, team_names) for match in matches[:3]))


def gameweek_outlook(fixtures: list[dict], team_id: int, team_names: dict[int, str], events: list[dict], *, horizon: int = 5) -> list[dict]:
    """Keep explicit event buckets so blank and double gameweeks remain visible."""
    if type(horizon) is not int or not 1 <= horizon <= 10:
        raise ValueError("Gameweek horizon must be between 1 and 10.")
    ordered = sorted((event for event in events if isinstance(event, dict) and type(event.get("id")) is int), key=lambda event: event["id"])
    next_event = next((event["id"] for event in ordered if event.get("is_next") is True), None)
    if next_event is None:
        current = next((event["id"] for event in ordered if event.get("is_current") is True), None)
        if current is not None:
            next_event = next((event["id"] for event in ordered if event["id"] > current), None)
    if next_event is None:
        return []
    matches = upcoming_fixtures_for_team(fixtures, team_id)
    buckets = []
    for event in [event for event in ordered if event["id"] >= next_event][:horizon]:
        group = [fixture_details(match, team_id, team_names) for match in matches if match.get("event") == event["id"]]
        buckets.append({"event": event["id"], "deadline_time": event.get("deadline_time"),
                        "fixtures": group, "kind": "blank" if not group else "double" if len(group) > 1 else "single"})
    return buckets
