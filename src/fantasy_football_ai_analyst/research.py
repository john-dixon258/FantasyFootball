"""Shared research workflow: filter identities/dates, retrieve, keep attribution."""

import re
from collections import Counter
from datetime import date, datetime, time, timezone
from pathlib import Path
from functools import lru_cache

from fantasy_football_ai_analyst.knowledge import _tokens, mentioned_players, search_documents, load_knowledge
from fantasy_football_ai_analyst import knowledge, semantic


# Some factual topics need actual topic vocabulary in the passage. The model's
# strong similarity for a player's name alone cannot establish a contract/ban.
FACTUAL_TOPICS = [
    ({"contract", "contracts", "renewal", "extension"}, {"contract", "contracts", "renewal", "extension", "agreement", "deal", "renewed"}),
    ({"transfer", "transfers", "loan"}, {"transfer", "transfers", "loan", "signed", "signing", "joins", "joined", "departure"}),
    ({"suspension", "suspended", "ban", "banned"}, {"suspension", "suspended", "ban", "banned", "disciplinary", "red", "yellow"}),
]


def _topic_supported(query: str, document: dict) -> bool:
    query_words = _tokens(query)
    words = _tokens(document.get("title", "") + " " + document["text"])
    return all(not (query_words & triggers) or bool(words & evidence) for triggers, evidence in FACTUAL_TOPICS)

def article_paths(directory: str | Path, fantasy_file: str | Path) -> list[Path]:
    paths = sorted(Path(directory).glob("*.json")) if Path(directory).exists() else []
    fantasy_file = Path(fantasy_file)
    if fantasy_file.exists():
        paths.append(fantasy_file)
    return paths


def load_research_corpus(bootstrap: Path, *, notes_file: Path | None, articles: list[Path]) -> tuple[list[dict], list[dict]]:
    """Cache normalization until any source file is added, removed or changed."""
    paths = [bootstrap] + ([notes_file] if notes_file else []) + articles
    try:
        signature = tuple((str(path.resolve()), path.stat().st_mtime_ns, path.stat().st_size) for path in paths)
    except OSError as error:
        raise ValueError(f"Could not inspect knowledge sources: {error}") from error
    return _cached_corpus(signature, notes_file is not None)


@lru_cache(maxsize=2)
def _cached_corpus(signature: tuple, has_notes: bool) -> tuple[list[dict], list[dict]]:
    paths = [Path(item[0]) for item in signature]
    return load_knowledge(paths[0], notes_file=paths[1] if has_notes else None,
                          article_files=paths[2:] if has_notes else paths[1:])


def _timestamp(document: dict) -> datetime | None:
    value = document.get("news_added") if document.get("source_type") == "fpl_news" else document.get("published_at")
    return datetime.fromisoformat(value.replace("Z", "+00:00")) if value else None


def filter_documents(documents: list[dict], players: list[dict], *, named: list[dict], club_id: int | None = None,
                     since: date | None = None, source: str = "all", scope: str = "first_team") -> list[dict]:
    names = {_tokens(player["player_name"]) for player in named}
    ids = {player["player_id"] for player in named}
    club_names = {_tokens(player["player_name"]) for player in players if player.get("team_id") == club_id}
    cutoff = datetime.combine(since, time.min, timezone.utc) if since else None
    selected = []
    for document in documents:
        document_names = {_tokens(name) for name in document.get("player_names", [])}
        if named and not (document.get("player_id") in ids or names & document_names):
            continue
        if club_id is not None and document.get("club_id") != club_id and not club_names & document_names:
            continue
        if scope == "first_team" and document.get("audience") == "other":
            continue
        kind = document["source_type"]
        if source == "articles" and kind not in {"club_article", "fpl_article"}:
            continue
        if source == "fpl_news" and kind != "fpl_news":
            continue
        if source == "methodology" and document.get("source_name") != "Touchline methodology":
            continue
        timestamp = _timestamp(document)
        if cutoff is not None and (timestamp is None or timestamp < cutoff):
            continue
        selected.append(document)
    return selected


def _unknown_person(query: str, players: list[dict]) -> bool:
    """Conservative guard for an explicit full name missing from the roster."""
    phrases = re.findall(r"\b[A-Z][a-z]+(?:['’-][A-Za-z]+)?\s+[A-Z][a-z]+(?:['’-][A-Za-z]+)?\b", query)
    starters = {"any", "is", "has", "does", "what", "who", "will", "can", "could", "should", "why", "how", "tell", "please", "the"}
    football_terms = {"expected", "goals", "assists", "points", "minutes", "per", "million", "form", "fpl", "fantasy", "premier", "league", "champions", "fixture", "difficulty", "goal", "involvements", "wildcard", "free", "hit", "bench", "boost"}
    for phrase in phrases:
        words = _tokens(phrase)
        if words & starters or words <= football_terms or words <= {"example", "fc"}:
            continue
        before = query[:query.find(phrase)].rstrip().casefold()
        person_context = bool(re.search(r"\b(on|about|for|is|has|will|did|can)$", before))
        name_first = query.startswith(phrase) and bool(_tokens(query) & {"injury", "news", "availability", "training", "contract"})
        if not person_context and not name_first:
            continue
        if not any(words <= _tokens(player["player_name"]) for player in players):
            if any(words <= _tokens(player.get("team_name") or "") for player in players):
                continue
            # Familiar team suffixes make the phrase a club query rather than a person.
            if not words & {"city", "united", "town", "forest", "palace", "villa", "fc"}:
                return True
    return False


def retrieve(documents: list[dict], players: list[dict], query: str, *, limit: int = 5,
             mode: str = "auto", index_directory: str | Path = semantic.INDEX_DIRECTORY,
             player_id: int | None = None, club_id: int | None = None, since: date | None = None,
             source: str = "all", scope: str = "first_team", min_similarity: float = 0.45, model=None) -> dict:
    if not isinstance(query, str) or not query.strip() or len(query) > 400:
        raise ValueError("Research needs a nonblank query of at most 400 characters.")
    if type(limit) is not int or not 1 <= limit <= 20:
        raise ValueError("Research limit must be a positive integer between 1 and 20.")
    if mode not in {"auto", "keyword", "semantic", "hybrid"} or source not in {"all", "articles", "fpl_news", "methodology"} or scope not in {"first_team", "all"}:
        raise ValueError("Unsupported research mode, source filter or scope.")
    named = mentioned_players(query, players)
    if player_id is not None:
        named = [player for player in players if player["player_id"] == player_id]
        if not named:
            raise ValueError("Player ID was not found in the current roster.")
    warnings = ["Saved evidence is not a live availability check. Verify dates and original sources.",
                "Retrieval scores measure relevance, not factual confidence. No generated answer is produced."]
    if len(named) > 1:
        warnings.append("The name is ambiguous. Results may cover several players; use a full name or player ID.")
    eligible = filter_documents(documents, players, named=named, club_id=club_id, since=since, source=source, scope=scope)
    eligible = [document for document in eligible if _topic_supported(query, document)]
    if not named and _unknown_person(query, players):
        eligible = []
        warnings.append("The full player name was not recognized in the current roster. No unrelated player news was substituted.")
    status = semantic.index_status(documents, directory=index_directory)
    actual_mode = mode
    if mode == "auto":
        actual_mode = "hybrid" if status["status"] == "ready" else "keyword"
        if actual_mode == "keyword":
            warnings.append(f"Using keyword search: {status['message']}")
    if actual_mode in {"semantic", "hybrid"} and status["status"] != "ready":
        raise ValueError(status["message"])
    lexical = search_documents(eligible, query, limit=max(1, len(eligible)), players=players)
    query_words = _tokens(query) - knowledge.get_stop_words()
    name_words = frozenset().union(*(_tokens(f"{player['player_name']} {player.get('alias', '')}") for player in named))
    topics = query_words - name_words - {"update", "updates", "news", "latest", "player", "players", "football"}
    lexical = [entry for entry in lexical if not named or not topics or topics & _tokens(entry["text"] + " " + entry.get("title", ""))]
    similarities, topic_scores = {}, {}
    if actual_mode in {"semantic", "hybrid"} and eligible:
        try:
            similarities = semantic.semantic_scores(documents, query, directory=index_directory, model=model)
            if named and topics:
                topic_scores = semantic.semantic_scores(documents, " ".join(sorted(topics)), directory=index_directory, model=model)
        except ValueError as error:
            if mode != "auto":
                raise
            warnings.append(f"Semantic search is unavailable; using keyword search. {error}")
            actual_mode = "keyword"
    candidates = {entry["document_id"]: entry for entry in eligible}
    semantic_rank = sorted((key for key in candidates if similarities.get(key, -1) >= min_similarity
                            and (not named or not topics or topic_scores.get(key, -1) >= min_similarity
                                 or topics & _tokens(candidates[key]["text"] + " " + candidates[key].get("title", "")))),
                           key=lambda key: (-similarities[key], key))
    lexical_ranks = {entry["document_id"]: rank for rank, entry in enumerate(lexical, 1)}
    semantic_ranks = {key: rank for rank, key in enumerate(semantic_rank, 1)}
    keys = set(lexical_ranks) if actual_mode == "keyword" else set(semantic_ranks) if actual_mode == "semantic" else set(lexical_ranks) | set(semantic_ranks)
    ranked = []
    for key in keys:
        entry = candidates[key]
        shared = query_words & _tokens(entry.get("title", "") + " " + entry["text"] + " " + " ".join(entry.get("player_names", [])))
        if actual_mode == "keyword":
            score = next(item["score"] for item in lexical if item["document_id"] == key)
        elif actual_mode == "semantic":
            score = similarities[key]
        else:
            score = (1 / (60 + lexical_ranks[key]) if key in lexical_ranks else 0) + (1 / (60 + semantic_ranks[key]) if key in semantic_ranks else 0)
        ranked.append({**entry, "matched_words": sorted(shared), "match_count": len(shared),
                       "score": score, "similarity": similarities.get(key), "topic_similarity": topic_scores.get(key), "retrieval_mode": actual_mode})
    ranked.sort(key=lambda entry: (-entry["score"], -(_timestamp(entry).timestamp() if _timestamp(entry) else 0), entry["document_id"]))
    counts, results, extra = Counter(), [], []
    for entry in ranked:
        key = entry.get("source_document_id", entry["document_id"])
        if counts[key]:
            extra.append(entry)
            continue
        counts[key] += 1
        results.append(entry)
        if len(results) == limit:
            break
    if len(results) < limit:
        for entry in extra:
            key = entry.get("source_document_id", entry["document_id"])
            if counts[key] < 2:
                counts[key] += 1
                results.append(entry)
                if len(results) == limit:
                    break
    if not results:
        warnings.append("No supporting evidence was found. A missing note does not confirm fitness.")
    now = datetime.now(timezone.utc)
    dated_evidence = [entry for entry in results if entry.get("source_name") != "Touchline methodology"]
    if any(_timestamp(entry) is None for entry in dated_evidence):
        warnings.append("At least one source date is unknown; it cannot establish a recent update.")
    if any(_timestamp(entry) and (now - _timestamp(entry)).total_seconds() > 14 * 86400 for entry in dated_evidence):
        warnings.append("At least one passage is more than 14 days old. Verify later updates before using it for availability.")
    return {"results": results, "matched_players": [player["player_name"] for player in named],
            "retrieval_method": {"keyword": "player-aware keyword retrieval", "semantic": "local semantic vector search", "hybrid": "local hybrid keyword and vector retrieval"}[actual_mode],
            "index_status": status["status"], "warnings": warnings}
