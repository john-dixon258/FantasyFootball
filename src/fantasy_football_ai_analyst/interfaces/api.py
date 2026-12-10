"""HTTP input and JSON output around the same analysis used by the CLI."""

import json
import logging
from datetime import datetime, timedelta, timezone
from datetime import date
from collections import Counter
from pathlib import Path
from typing import Annotated, Literal
from urllib.parse import urlsplit

from fastapi import Depends, FastAPI, HTTPException, Query, Request, Response
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, ConfigDict, Field, field_validator

from fantasy_football_ai_analyst.analysis import (
    add_next_opponent,
    gameweek_outlook,
    find_players,
    resolve_team_filter,
    shortlist_players,
)
from fantasy_football_ai_analyst.answers import (
    AnswerBusyError,
    AnswerError,
    generate_grounded_answer,
    generation_status,
)
from fantasy_football_ai_analyst.data import load_fixtures, load_players
from fantasy_football_ai_analyst.evidence import EvidenceInputError, prepare_evidence
from fantasy_football_ai_analyst.player import Player
from fantasy_football_ai_analyst.fpl_sync import dataset_summary, refresh_fpl_data, resolve_snapshot_paths
from fantasy_football_ai_analyst.research import article_paths, load_research_corpus, retrieve
from fantasy_football_ai_analyst import semantic


PLAYER_DATA_FILE = Path("data/local/fpl-bootstrap.json")
FIXTURE_DATA_FILE = Path("data/local/fpl-fixtures.json")
KNOWLEDGE_NOTES_FILE = Path("data/local/football-notes.json")
ARTICLE_DIRECTORY = Path("data/local/club-site-news")
FANTASY_ARTICLES_FILE = Path("data/local/fpl-articles.json")
KNOWLEDGE_INDEX_DIRECTORY = semantic.INDEX_DIRECTORY
WEB_DIRECTORY = Path(__file__).resolve().parents[1] / "web"
logger = logging.getLogger(__name__)

app = FastAPI(
    title="Fantasy Football Analyst",
    description="Explore saved FPL statistics and fixtures. These are not predictions.",
    version="0.1.0",
)
app.mount("/assets", StaticFiles(directory=WEB_DIRECTORY), name="assets")


class FixtureResponse(BaseModel):
    fixture_id: int | None
    event: int | None
    opponent_id: int
    opponent_name: str | None
    is_home: bool
    kickoff_time: datetime | None
    difficulty: int | None


class PlayerResponse(BaseModel):
    """The JSON contract, including calculated properties on our Player record."""

    model_config = ConfigDict(from_attributes=True)

    player_id: int | None
    name: str
    team_id: int
    team_name: str | None
    position: str
    price: float
    total_points: int
    minutes: int | None
    goals: int | None
    assists: int | None
    next_opponent: str | None
    points_per_million: float | None
    points_per_90: float | None
    status: str | None = None
    news: str | None = None
    news_added: datetime | None = None
    chance_of_playing_next_round: int | None = None
    chance_of_playing_this_round: int | None = None
    upcoming_fixtures: list[FixtureResponse] = Field(default_factory=list)
    form: float | None = None
    points_per_game: float | None = None
    selected_by_percent: float | None = None
    expected_goals: float | None = None
    expected_assists: float | None = None
    expected_goal_involvements: float | None = None
    expected_involvements_per_90: float | None = None
    starts: int | None = None


class PlayerResults(BaseModel):
    players: list[PlayerResponse]
    count: int = Field(description="Number of players returned, after any limit.")
    warnings: list[str] = Field(default_factory=list)


class TeamResponse(BaseModel):
    team_id: int
    name: str


class DatasetResponse(BaseModel):
    player_count: int
    team_count: int
    players_file_saved_at: datetime
    fixtures_file_saved_at: datetime
    fixture_count: int
    fetched_at: datetime | None
    freshness: Literal["fresh", "stale", "unknown"]
    warnings: list[str]
    current_gameweek: int | None
    next_gameweek: int | None
    next_deadline: datetime | None
    last_refresh_attempt: dict | None


class RefreshResponse(BaseModel):
    status: Literal["success", "failed", "busy"]
    attempted_at: datetime
    refreshed_at: datetime | None
    player_count: int | None
    fixture_count: int | None
    error: str | None
    message: str


class GameweekResponse(BaseModel):
    event: int
    deadline_time: datetime | None
    fixtures: list[FixtureResponse]
    kind: Literal["blank", "single", "double"]


class TeamOutlookResponse(BaseModel):
    team_id: int
    team_name: str
    gameweeks: list[GameweekResponse]
    warnings: list[str] = Field(default_factory=list)


class EvidenceResponse(BaseModel):
    document_id: str
    source_document_id: str
    chunk_index: int
    title: str
    text: str
    player_id: int | None
    player_name: str | None
    player_names: list[str]
    source_type: Literal["fpl_news", "curated_note", "club_article", "fpl_article"]
    source_name: str
    source_file: str | None
    source_url: str | None
    news_added: datetime | None
    published_at: datetime | None
    retrieved_at: datetime | None
    matched_words: list[str]
    match_count: int
    score: float = Field(description="Retrieval ranking score, not a confidence or probability.")
    similarity: float | None = None
    retrieval_mode: str = "keyword"
    club_id: int | None = None
    audience: str = "unknown"


class KnowledgeResults(BaseModel):
    query: str
    results: list[EvidenceResponse]
    count: int
    document_count: int
    matched_players: list[str]
    status: Literal["evidence_found", "insufficient_evidence"]
    retrieval_method: str = "player-aware keyword retrieval"
    index_status: str = "missing"
    warnings: list[str]


class ResearchEvidenceRequest(BaseModel):
    """Validated browser input for a local, inspectable model context."""

    model_config = ConfigDict(extra="forbid")

    question: str = Field(min_length=1, max_length=400, pattern=r"\S")
    player_ids: list[Annotated[int, Field(gt=0, strict=True)]] = Field(default_factory=list, max_length=2)
    mode: Literal["auto", "keyword", "semantic", "hybrid"] = "auto"
    limit: int = Field(default=5, ge=1, le=10)
    club_id: int | None = Field(default=None, gt=0)
    since: date | None = None
    source: Literal["all", "articles", "fpl_news", "methodology"] = "all"
    scope: Literal["first_team", "all"] = "first_team"

    @field_validator("player_ids")
    @classmethod
    def unique_players(cls, value: list[int]) -> list[int]:
        if len(set(value)) != len(value):
            raise ValueError("Choose each player only once.")
        return value


class PreparedEvidenceResponse(BaseModel):
    schema_version: Literal["1"]
    question: str
    prepared_at: datetime
    status: Literal["ready", "needs_clarification", "insufficient_evidence"]
    dataset: dict
    players: list[dict]
    passages: list[dict]
    retrieval: dict
    warnings: list[str]
    limitations: list[str]


class GenerationStatusResponse(BaseModel):
    provider: Literal["openai"]
    model: str
    configured: bool
    sdk_installed: bool
    ready: bool
    message: str
    shares_evidence: Literal[True]


class GroundedClaimResponse(BaseModel):
    text: str
    citation_ids: list[str]


class AnswerCitationResponse(BaseModel):
    citation_id: str
    title: str
    source_name: str
    source_url: str | None
    kind: Literal["player_snapshot", "passage"]


class TokenUsageResponse(BaseModel):
    input_tokens: int
    output_tokens: int
    total_tokens: int


class GroundedAnswerResponse(BaseModel):
    status: Literal["answered", "insufficient_evidence", "needs_clarification"]
    claims: list[GroundedClaimResponse]
    limitations: list[str]
    citations: list[AnswerCitationResponse]
    evidence: PreparedEvidenceResponse
    provider: Literal["openai"] | None
    model: str | None
    usage: TokenUsageResponse | None
    generated_at: datetime


def get_data(request: Request) -> tuple[list[Player], list[dict], dict[int, str]]:
    """Read once per request so replacing a snapshot needs no server restart."""
    try:
        players_path, fixtures_path = resolve_snapshot_paths(PLAYER_DATA_FILE, FIXTURE_DATA_FILE)
        request.state.snapshot_paths = (players_path, fixtures_path)
        players, team_names = load_players(players_path)
        fixtures = load_fixtures(fixtures_path)
    except ValueError as error:
        logger.error("Cannot load local FPL data: %s", error)
        raise HTTPException(
            status_code=503,
            detail="Local FPL data is unavailable or invalid. Check the saved JSON files and server log.",
        ) from error
    return players, fixtures, team_names


def get_knowledge() -> tuple[list[dict], list[dict]]:
    """Search reads player news independently of fixture-file availability."""
    try:
        players_path, _ = resolve_snapshot_paths(PLAYER_DATA_FILE, FIXTURE_DATA_FILE)
        return load_research_corpus(
            players_path,
            notes_file=KNOWLEDGE_NOTES_FILE if KNOWLEDGE_NOTES_FILE.exists() else None,
            articles=article_paths(ARTICLE_DIRECTORY, FANTASY_ARTICLES_FILE),
        )
    except ValueError as error:
        logger.error("Cannot load local knowledge: %s", error)
        raise HTTPException(status_code=503, detail=str(error)) from error


@app.get(
    "/knowledge/search", response_model=KnowledgeResults,
    responses={503: {"description": "Knowledge source or NLTK corpus unavailable"}},
)
def search_knowledge(
    data: Annotated[tuple[list[dict], list[dict]], Depends(get_knowledge)],
    query: Annotated[str, Query(min_length=1, max_length=400, pattern=r"\S")],
    limit: Annotated[int, Query(ge=1, le=20)] = 5,
    mode: Literal["auto", "keyword", "semantic", "hybrid"] = "auto",
    player_id: Annotated[int | None, Query(gt=0)] = None,
    club_id: Annotated[int | None, Query(gt=0)] = None,
    since: date | None = None,
    source: Literal["all", "articles", "fpl_news", "methodology"] = "all",
    scope: Literal["first_team", "all"] = "first_team",
) -> KnowledgeResults:
    """Retrieve sourced evidence. This endpoint does not generate an LLM answer."""
    documents, players = data
    if player_id is not None and not any(player["player_id"] == player_id for player in players):
        raise HTTPException(status_code=404, detail="Player ID was not found in the current roster.")
    if club_id is not None and not any(player.get("team_id") == club_id for player in players):
        raise HTTPException(status_code=404, detail="Club ID was not found in the current roster.")
    try:
        outcome = retrieve(documents, players, query, limit=limit, mode=mode, index_directory=KNOWLEDGE_INDEX_DIRECTORY,
                           player_id=player_id, club_id=club_id, since=since, source=source, scope=scope)
        results = outcome["results"]
    except ValueError as error:
        logger.error("Knowledge search unavailable: %s", error)
        raise HTTPException(status_code=503, detail=str(error)) from error
    warnings = outcome["warnings"]
    now = datetime.now(timezone.utc)
    dated_news = [result for result in results if result["source_type"] == "fpl_news"]
    if any(not result["news_added"] for result in dated_news):
        warnings.append("At least one FPL note has no news-added timestamp; its age is unknown.")
    if any(result["news_added"] and (
        now - datetime.fromisoformat(result["news_added"].replace("Z", "+00:00"))
    ) > timedelta(days=14) for result in dated_news):
        warnings.append("At least one FPL note was added more than 14 days ago. This is an age flag, not a fitness assessment.")
    return KnowledgeResults(
        query=query.strip(), results=[EvidenceResponse.model_validate(result) for result in results],
        count=len(results), document_count=len(documents), matched_players=outcome["matched_players"],
        status="evidence_found" if results else "insufficient_evidence", warnings=warnings,
        retrieval_method=outcome["retrieval_method"], index_status=outcome["index_status"],
    )


@app.get("/knowledge/index")
def knowledge_index_status(data: Annotated[tuple[list[dict], list[dict]], Depends(get_knowledge)]) -> dict:
    documents, _ = data
    return {**semantic.index_status(documents, directory=KNOWLEDGE_INDEX_DIRECTORY),
            "document_count": len({entry["source_document_id"] for entry in documents}),
            "sources": dict(Counter(entry["source_type"] for entry in documents))}


def _require_same_origin(request: Request) -> None:
    origin = request.headers.get("origin")
    if not origin:
        return
    try:
        source = urlsplit(origin)
    except ValueError as error:
        raise HTTPException(status_code=403, detail="Invalid request origin.") from error
    if source.netloc.casefold() != request.url.netloc.casefold() or source.scheme != request.url.scheme:
        raise HTTPException(status_code=403, detail="This action must be requested from the application's origin.")


@app.post(
    "/research/evidence", response_model=PreparedEvidenceResponse,
    responses={422: {"description": "Invalid question, player selection or filters"},
               503: {"description": "Saved evidence or local retrieval is unavailable"}},
)
def prepare_research_evidence(request: Request, inputs: ResearchEvidenceRequest) -> PreparedEvidenceResponse:
    """Preview the statistics and sourced passages; no LLM or provider is called."""
    _require_same_origin(request)
    return PreparedEvidenceResponse.model_validate(_prepare_research_bundle(inputs))


def _prepare_research_bundle(inputs: ResearchEvidenceRequest) -> dict:
    """Both preview and answer actions prepare evidence from server-owned paths."""
    try:
        bundle = prepare_evidence(
            inputs.question,
            players_file=PLAYER_DATA_FILE,
            fixtures_file=FIXTURE_DATA_FILE,
            notes_file=KNOWLEDGE_NOTES_FILE if KNOWLEDGE_NOTES_FILE.exists() else None,
            article_files=article_paths(ARTICLE_DIRECTORY, FANTASY_ARTICLES_FILE),
            index_directory=KNOWLEDGE_INDEX_DIRECTORY,
            player_ids=inputs.player_ids,
            mode=inputs.mode,
            limit=inputs.limit,
            club_id=inputs.club_id,
            since=inputs.since,
            source=inputs.source,
            scope=inputs.scope,
        )
    except EvidenceInputError as error:
        raise HTTPException(status_code=422, detail=str(error)) from error
    except (OSError, ValueError) as error:
        logger.error("Cannot prepare research evidence: %s", error)
        raise HTTPException(
            status_code=503,
            detail="Saved evidence is unavailable. Check the local data, retrieval settings and server log.",
        ) from error
    return bundle


@app.get("/research/status", response_model=GenerationStatusResponse)
def research_generation_status() -> GenerationStatusResponse:
    """Report local configuration without contacting a provider or returning keys."""
    return GenerationStatusResponse.model_validate(generation_status())


@app.post(
    "/research/answer", response_model=GroundedAnswerResponse,
    responses={409: {"description": "Another answer is being generated"},
               422: {"description": "Invalid question, player selection or filters"},
               503: {"description": "Evidence or answer generation is unavailable"}},
)
def answer_research_question(request: Request, inputs: ResearchEvidenceRequest) -> GroundedAnswerResponse:
    """Generate only on this explicit action, using freshly prepared local evidence."""
    _require_same_origin(request)
    bundle = _prepare_research_bundle(inputs)
    try:
        answer = generate_grounded_answer(bundle)
    except AnswerBusyError as error:
        raise HTTPException(status_code=409, detail=str(error)) from error
    except AnswerError as error:
        logger.warning("Grounded answer unavailable: %s", error)
        raise HTTPException(status_code=503, detail=str(error)) from error
    return GroundedAnswerResponse.model_validate(answer)


@app.post("/knowledge/index")
def build_knowledge_index(request: Request, response: Response,
                         data: Annotated[tuple[list[dict], list[dict]], Depends(get_knowledge)]) -> dict:
    _require_same_origin(request)
    try:
        report = semantic.build_index(data[0], directory=KNOWLEDGE_INDEX_DIRECTORY)
    except ValueError as error:
        logger.error("Index build failed: %s", error)
        raise HTTPException(status_code=503, detail=str(error)) from error
    if report["status"] == "busy":
        response.status_code = 409
    return report


@app.get("/health")
def health() -> dict[str, str]:
    """Check that the server responds; this does not check data availability."""
    return {"status": "ok"}


@app.get("/", include_in_schema=False)
def dashboard() -> FileResponse:
    """Serve the browser interface alongside the JSON endpoints."""
    return FileResponse(WEB_DIRECTORY / "index.html", media_type="text/html")


@app.get("/teams", response_model=list[TeamResponse])
def list_teams() -> list[TeamResponse]:
    """Return the complete bootstrap team lookup for the browser's dropdown."""
    try:
        players_path, _ = resolve_snapshot_paths(PLAYER_DATA_FILE, FIXTURE_DATA_FILE)
        _, team_names = load_players(players_path)
    except ValueError as error:
        logger.error("Cannot load local team names: %s", error)
        raise HTTPException(status_code=503, detail="Local team information is unavailable.") from error
    return [
        TeamResponse(team_id=team_id, name=name)
        for team_id, name in sorted(team_names.items(), key=lambda team: team[1].casefold())
    ]


@app.get("/dataset", response_model=DatasetResponse)
def dataset_info() -> DatasetResponse:
    """Describe actual fetch time, gameweek context and the last refresh attempt."""
    try:
        return DatasetResponse.model_validate(dataset_summary(PLAYER_DATA_FILE, FIXTURE_DATA_FILE))
    except (OSError, ValueError) as error:
        logger.error("Cannot inspect local FPL snapshots: %s", error)
        raise HTTPException(status_code=503, detail="Local snapshot information is unavailable.") from error


@app.post("/dataset/refresh", response_model=RefreshResponse,
          responses={409: {"description": "Refresh already running"}, 503: {"description": "Refresh failed; prior snapshot retained"}})
def refresh_dataset(request: Request, response: Response) -> RefreshResponse:
    """Fetch a consistent new snapshot without requiring an existing dataset."""
    _require_same_origin(request)
    report = refresh_fpl_data(PLAYER_DATA_FILE, FIXTURE_DATA_FILE)
    response.status_code = {"success": 200, "busy": 409, "failed": 503}[report["status"]]
    return RefreshResponse.model_validate(report)


@app.get("/teams/{team_id}/outlook", response_model=TeamOutlookResponse)
def team_outlook(
    request: Request,
    team_id: int,
    data: Annotated[tuple[list[Player], list[dict], dict[int, str]], Depends(get_data)],
    horizon: Annotated[int, Query(ge=1, le=10)] = 5,
) -> TeamOutlookResponse:
    """Explicit gameweek buckets preserve blanks and doubles in the saved schedule."""
    _, fixtures, teams = data
    if team_id not in teams:
        raise HTTPException(status_code=404, detail="Team was not found in this snapshot.")
    try:
        payload = json.loads(request.state.snapshot_paths[0].read_text(encoding="utf-8-sig"))
        events = payload.get("events", []) if isinstance(payload, dict) else []
        if not isinstance(events, list):
            raise ValueError("Saved events must be an array.")
        outlook = gameweek_outlook(fixtures, team_id, teams, events, horizon=horizon)
    except (OSError, ValueError) as error:
        logger.error("Cannot load team outlook: %s", error)
        raise HTTPException(status_code=503, detail="Saved gameweek information is unavailable.") from error
    return TeamOutlookResponse(team_id=team_id, team_name=teams[team_id], gameweeks=outlook,
                               warnings=[] if outlook else ["No upcoming gameweek metadata is available."])


@app.get(
    "/players",
    response_model=PlayerResults,
    responses={503: {"description": "Local data unavailable"}},
)
def list_players(
    data: Annotated[tuple[list[Player], list[dict], dict[int, str]], Depends(get_data)],
    position: Annotated[
        str | None, Query(pattern="^([Gg][Kk]|[Dd][Ee][Ff]|[Mm][Ii][Dd]|[Ff][Ww][Dd])$")
    ] = None,
    team: str | None = None,
    availability: Literal["available", "flagged", "unknown"] | None = None,
    max_price: Annotated[float | None, Query(ge=0, allow_inf_nan=False)] = None,
    min_minutes: Annotated[int, Query(ge=0)] = 0,
    sort_by: Literal["points", "price", "points-per-million", "points-per-90", "form", "points-per-game", "expected-involvements-per-90"] = "points",
    limit: Annotated[int, Query(gt=0, le=1000)] = 20,
) -> PlayerResults:
    """Shortlist players; an unknown team skips that filter and returns a warning."""
    players, fixtures, team_names = data
    warnings = []
    if team is not None and resolve_team_filter(players, team) is None:
        warnings.append(f"Team '{team}' was not recognized; the team filter was skipped.")
    selected = shortlist_players(
        players,
        position=position,
        team=team,
        availability=availability,
        max_price=max_price,
        min_minutes=min_minutes,
        sort_by=sort_by,
        limit=limit,
    )
    return PlayerResults(
        players=[
            PlayerResponse.model_validate(add_next_opponent(player, fixtures, team_names))
            for player in selected
        ],
        count=len(selected),
        warnings=warnings,
    )


@app.get(
    "/compare",
    response_model=PlayerResults,
    responses={
        404: {"description": "Player ID not found"},
        503: {"description": "Local data unavailable"},
    },
)
def compare_players(
    data: Annotated[tuple[list[Player], list[dict], dict[int, str]], Depends(get_data)],
    player_one: Annotated[int, Query(gt=0)],
    player_two: Annotated[int, Query(gt=0)],
) -> PlayerResults:
    """Return two players in the requested order, selected by their FPL IDs."""
    players, fixtures, team_names = data
    try:
        selected = find_players(players, [str(player_one), str(player_two)])
    except ValueError as error:
        raise HTTPException(
            status_code=404, detail="One or both player IDs were not found."
        ) from error
    return PlayerResults(
        players=[
            PlayerResponse.model_validate(add_next_opponent(player, fixtures, team_names))
            for player in selected
        ],
        count=len(selected),
    )
