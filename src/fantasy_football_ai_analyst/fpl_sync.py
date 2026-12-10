"""Download, validate and activate one consistent local FPL snapshot.

The current pointer is the only file replaced on publication. Readers see either
the old complete generation or the new one; original manual exports are retained.
"""

import json
import logging
import ssl
import threading
import uuid
from datetime import datetime, timedelta, timezone
from http.client import HTTPException
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

import truststore
from pydantic import AwareDatetime, BaseModel, ConfigDict, Field, StrictBool, StrictInt, ValidationError

from fantasy_football_ai_analyst.data import load_fixtures, load_players
from fantasy_football_ai_analyst.local_files import process_lock as _process_lock, write_json_atomic


BOOTSTRAP_URL = "https://fantasy.premierleague.com/api/bootstrap-static/"
FIXTURES_URL = "https://fantasy.premierleague.com/api/fixtures/"
STALE_AFTER = timedelta(hours=24)
logger = logging.getLogger(__name__)
_refresh_lock = threading.Lock()


class Event(BaseModel):
    """Validate the event fields used for the gameweek overview."""

    model_config = ConfigDict(extra="ignore")
    id: StrictInt = Field(gt=0)
    deadline_time: AwareDatetime
    is_current: StrictBool = False
    is_next: StrictBool = False
    finished: StrictBool = False


class SnapshotPointer(BaseModel):
    model_config = ConfigDict(extra="forbid")
    generation: str = Field(pattern=r"^[a-f0-9]{32}$")
    player_filename: str
    fixture_filename: str
    fetched_at: AwareDatetime
    player_count: StrictInt = Field(gt=0)
    fixture_count: StrictInt = Field(gt=0)


def fetch_fpl_json(url: str):
    """Read a bounded JSON response over verified HTTPS, with a timeout."""
    request = Request(url, headers={"User-Agent": "TouchlineFPLAnalyst/0.1", "Accept": "application/json"})
    try:
        with urlopen(request, timeout=15, context=truststore.SSLContext(ssl.PROTOCOL_TLS_CLIENT)) as response:
            if response.headers.get_content_type() != "application/json":
                raise ValueError("FPL returned a response that was not JSON.")
            raw = response.read(16 * 1024 * 1024 + 1)
            if len(raw) > 16 * 1024 * 1024:
                raise ValueError("FPL response exceeded the 16 MB download limit.")
            return json.loads(raw.decode("utf-8-sig"))
    except HTTPError as error:
        error.close()
        raise ValueError(f"FPL request failed with HTTP {error.code}.") from error
    except (URLError, OSError, HTTPException, UnicodeError, json.JSONDecodeError) as error:
        raise ValueError(f"Could not download FPL data: {error}") from error


def _read_object(path: Path) -> dict:
    try:
        result = json.loads(path.read_text(encoding="utf-8-sig"))
    except (OSError, UnicodeError, ValueError) as error:
        raise ValueError(f"Could not read snapshot metadata '{path}': {error}") from error
    if not isinstance(result, dict):
        raise ValueError(f"Snapshot metadata '{path}' must be an object.")
    return result


def _pointer(players_file: Path, fixtures_file: Path) -> SnapshotPointer | None:
    path = players_file.parent / "fpl-current.json"
    if not path.exists():
        return None
    try:
        pointer = SnapshotPointer.model_validate(_read_object(path))
    except ValidationError as error:
        raise ValueError(f"Invalid current snapshot pointer: {error}") from error
    if (pointer.player_filename, pointer.fixture_filename) != (players_file.name, fixtures_file.name):
        return None
    if players_file.parent.resolve() != fixtures_file.parent.resolve():
        raise ValueError("Player and fixture snapshots must share a directory.")
    return pointer


def resolve_snapshot_paths(players_file: str | Path, fixtures_file: str | Path) -> tuple[Path, Path]:
    """Resolve the pointer once for a consistent pair; support manual exports too."""
    players_path, fixtures_path, _ = resolve_snapshot_inputs(players_file, fixtures_file)
    return players_path, fixtures_path


def resolve_snapshot_inputs(
    players_file: str | Path, fixtures_file: str | Path
) -> tuple[Path, Path, datetime | None]:
    """Pin files and their actual fetch time together before reading any content."""
    players_file, fixtures_file = Path(players_file), Path(fixtures_file)
    pointer = _pointer(players_file, fixtures_file)
    if pointer is None:
        return players_file, fixtures_file, None
    directory = players_file.parent / "snapshots" / pointer.generation
    return directory / "bootstrap.json", directory / "fixtures.json", pointer.fetched_at


def _validate_candidate(bootstrap: dict, fixtures: list, players_path: Path, fixtures_path: Path) -> tuple[int, int]:
    if not isinstance(bootstrap, dict) or not all(isinstance(bootstrap.get(key), list) and bootstrap[key] for key in ("elements", "teams", "events")):
        raise ValueError("FPL bootstrap must contain nonempty elements, teams and events arrays.")
    if not isinstance(fixtures, list) or not fixtures:
        raise ValueError("FPL fixtures must be a nonempty array.")
    try:
        events = [Event.model_validate(event) for event in bootstrap["events"]]
    except ValidationError as error:
        raise ValueError(f"Invalid FPL gameweek: {error}") from error
    ids = [event.id for event in events]
    if len(ids) != len(set(ids)) or sum(event.is_current for event in events) > 1 or sum(event.is_next for event in events) > 1:
        raise ValueError("Duplicate or contradictory FPL gameweek records.")
    write_json_atomic(players_path, bootstrap)
    write_json_atomic(fixtures_path, fixtures)
    players, teams = load_players(players_path)
    load_fixtures(fixtures_path)
    if any(player.player_id is None or player.team_id not in teams for player in players):
        raise ValueError("Every refreshed player needs an ID and a known team.")
    seen = set()
    for fixture in fixtures:
        identifier = fixture.get("id")
        if type(identifier) is not int or identifier <= 0 or identifier in seen:
            raise ValueError("Every refreshed fixture needs a unique positive integer ID.")
        seen.add(identifier)
        if fixture["team_h"] not in teams or fixture["team_a"] not in teams or fixture["team_h"] == fixture["team_a"]:
            raise ValueError("Fixture teams must be distinct and present in this bootstrap.")
        event = fixture.get("event")
        if event is not None and (type(event) is not int or event not in ids):
            raise ValueError("Fixture references an unknown gameweek.")
    return len(players), len(fixtures)


def refresh_fpl_data(players_file: str | Path, fixtures_file: str | Path) -> dict:
    """Keep the previous generation active unless the whole refresh succeeds."""
    players_file, fixtures_file = Path(players_file), Path(fixtures_file)
    if players_file.parent.resolve() != fixtures_file.parent.resolve():
        raise ValueError("Player and fixture snapshots must share a directory.")
    report = {"status": "busy", "attempted_at": datetime.now(timezone.utc).isoformat(),
              "refreshed_at": None, "player_count": None, "fixture_count": None,
              "error": None, "message": "Another refresh is already running. Try again shortly."}
    if not _refresh_lock.acquire(blocking=False):
        return report
    try:
        # A file lock covers other local server/CLI processes; OS ownership is
        # released even if a process exits midway through a download.
        with _process_lock(players_file.parent / ".fpl-refresh.lock") as acquired:
            if not acquired:
                return report
            try:
                bootstrap, fixtures = fetch_fpl_json(BOOTSTRAP_URL), fetch_fpl_json(FIXTURES_URL)
                generation = uuid.uuid4().hex
                directory = players_file.parent / "snapshots" / generation
                counts = _validate_candidate(bootstrap, fixtures, directory / "bootstrap.json", directory / "fixtures.json")
                fetched_at = datetime.now(timezone.utc).isoformat()
                pointer = SnapshotPointer(generation=generation, player_filename=players_file.name,
                                          fixture_filename=fixtures_file.name, fetched_at=fetched_at,
                                          player_count=counts[0], fixture_count=counts[1])
                write_json_atomic(players_file.parent / "fpl-current.json", pointer.model_dump(mode="json"))
                report.update(status="success", refreshed_at=fetched_at, player_count=counts[0], fixture_count=counts[1],
                              message="Players and fixtures refreshed successfully.")
            except (ValueError, OSError) as error:
                logger.warning("FPL refresh failed: %s", error)
                report.update(status="failed", error=str(error), message="Refresh failed. Any previous snapshot remains available.")
            # Write while holding the process lock so a slower old attempt cannot
            # overwrite the outcome of a newer refresh from another process.
            try:
                write_json_atomic(players_file.parent / "fpl-refresh-report.json", report)
            except ValueError as error:
                logger.error("Could not save refresh report: %s", error)
                report["message"] += " The refresh report could not be saved."
    except (ValueError, OSError) as error:
        logger.warning("FPL refresh failed: %s", error)
        report.update(status="failed", error=str(error), message="Could not access snapshot storage. Any previous snapshot remains available.")
    finally:
        _refresh_lock.release()
    return report


def dataset_summary(
    players_file: str | Path, fixtures_file: str | Path, *, now: datetime | None = None,
    snapshot: tuple[Path, Path, datetime | None] | None = None,
) -> dict:
    """Distinguish a verified fetch time from the save time of a manual export."""
    players_file, fixtures_file = Path(players_file), Path(fixtures_file)
    players_path, fixtures_path, fetched_at = snapshot or resolve_snapshot_inputs(players_file, fixtures_file)
    players, teams = load_players(players_path)
    fixtures = load_fixtures(fixtures_path)
    payload = json.loads(players_path.read_text(encoding="utf-8-sig"))
    events = payload.get("events", []) if isinstance(payload, dict) else []
    if not isinstance(events, list):
        raise ValueError("Saved FPL events must be an array.")
    current = next((event for event in events if isinstance(event, dict) and event.get("is_current") is True), None)
    upcoming = next((event for event in events if isinstance(event, dict) and event.get("is_next") is True), None)
    warnings = []
    now = now or datetime.now(timezone.utc)
    freshness = "unknown"
    if fetched_at is None:
        warnings.append("These are manually saved files. Their source update time is unknown; refresh to verify freshness.")
    elif fetched_at > now + timedelta(minutes=5):
        warnings.append("The snapshot fetch time is in the future. Check the system clock.")
    else:
        freshness = "stale" if now - fetched_at > STALE_AFTER else "fresh"
        if freshness == "stale":
            warnings.append("Player and fixture data were fetched more than 24 hours ago.")
    deadline = upcoming.get("deadline_time") if upcoming else None
    if deadline:
        try:
            parsed = datetime.fromisoformat(deadline.replace("Z", "+00:00"))
            if parsed.utcoffset() is None:
                raise ValueError("Missing deadline timezone.")
            if parsed <= now:
                warnings.append("The saved next-gameweek deadline has passed. Refresh before planning your team.")
                freshness = "stale"
        except (ValueError, AttributeError) as error:
            raise ValueError("Saved next-gameweek deadline is invalid.") from error
    report_file = players_file.parent / "fpl-refresh-report.json"
    last_attempt = None
    if report_file.exists():
        try:
            last_attempt = _read_object(report_file)
        except ValueError as error:
            logger.warning("Refresh report is unreadable: %s", error)
            warnings.append("The last refresh report is unreadable. Snapshot data is still available.")
    if last_attempt and last_attempt.get("status") == "failed":
        warnings.append("The last refresh failed. Showing the last saved snapshot.")
    return {"player_count": len(players), "team_count": len(teams), "fixture_count": len(fixtures),
            "players_file_saved_at": datetime.fromtimestamp(players_path.stat().st_mtime, timezone.utc),
            "fixtures_file_saved_at": datetime.fromtimestamp(fixtures_path.stat().st_mtime, timezone.utc),
            "fetched_at": fetched_at, "freshness": freshness, "warnings": warnings,
            "current_gameweek": current.get("id") if current else None,
            "next_gameweek": upcoming.get("id") if upcoming else None,
            "next_deadline": deadline, "last_refresh_attempt": last_attempt}
