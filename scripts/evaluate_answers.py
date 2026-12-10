"""Inspect fictional answer cases offline; use --live for bounded paid calls.

This evaluates answer generation from fixed evidence, independently of retrieval.
Mechanical checks do not establish whether the cited text supports a claim.
"""

import argparse
import copy
import hashlib
import html
import json
import re
import sys
from collections.abc import Sequence
from datetime import datetime, timezone
from pathlib import Path
from time import perf_counter
from uuid import uuid4

from fantasy_football_ai_analyst import answers


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_FIXTURE = PROJECT_ROOT / "tests/fixtures/answer_eval.json"
DEFAULT_OUTPUT = PROJECT_ROOT / ".cache/answer-evaluations"
REVIEW_LIMIT = "Mechanical checks verify status and references, not factual support. Human review is still required."


def _index_records(records: list[dict], key: str) -> dict:
    if not isinstance(records, list) or any(not isinstance(item, dict) for item in records):
        raise ValueError(f"Evaluation {key} records must be an array of objects.")
    identifiers = [item.get(key) for item in records]
    if any(value is None for value in identifiers) or len(set(identifiers)) != len(identifiers):
        raise ValueError(f"Evaluation {key} values must be present and unique.")
    return dict(zip(identifiers, records))


def _requires_provider(evidence: dict) -> bool:
    status = evidence.get("status")
    if status not in {"ready", "needs_clarification", "insufficient_evidence"}:
        raise ValueError("Evaluation evidence has an unknown status.")
    return status == "ready" and bool(evidence.get("players") or evidence.get("passages"))


def load_cases(path: Path = DEFAULT_FIXTURE) -> list[dict]:
    """Expand a small, versioned fixture into the exact evidence used per case."""
    try:
        fixture = json.loads(path.read_text(encoding="utf-8"))
        if fixture["schema_version"] != "1":
            raise ValueError("Unsupported evaluation fixture version.")
        prepared = datetime.fromisoformat(fixture["prepared_at"])
        if prepared.utcoffset() is None:
            raise ValueError("Evaluation preparation time must include a timezone.")
        players = _index_records(fixture["players"], "player_id")
        passages = _index_records(fixture["passages"], "source_document_id")
        cases = fixture["cases"]
        if not isinstance(cases, list) or not 1 <= len(cases) <= 20:
            raise ValueError("Provide between one and twenty evaluation cases.")
        seen, expanded = set(), []
        for case in cases:
            identifier = case["id"]
            if not isinstance(identifier, str) or not re.fullmatch(r"[a-z0-9-]{1,64}", identifier) or identifier in seen:
                raise ValueError("Evaluation case IDs must be unique short lowercase identifiers.")
            seen.add(identifier)
            question = case["question"]
            if not isinstance(question, str) or not 1 <= len(question.strip()) <= 400:
                raise ValueError(f"Evaluation case {identifier} needs a short nonblank question.")
            player_ids, document_ids = case["player_ids"], case["source_document_ids"]
            if len(player_ids) > 2 or len(set(player_ids)) != len(player_ids) or len(set(document_ids)) != len(document_ids):
                raise ValueError(f"Evaluation case {identifier} has an invalid selection.")
            if len(document_ids) > 10:
                raise ValueError("Evaluation evidence is limited to ten passages per case.")
            selected_players = [dict(copy.deepcopy(players[value]), citation_id=f"P{index}") for index, value in enumerate(player_ids, 1)]
            selected_passages = [dict(copy.deepcopy(passages[value]), citation_id=f"S{index}") for index, value in enumerate(document_ids, 1)]
            status, expected = case["status"], case["expected"]
            if status not in {"ready", "needs_clarification", "insufficient_evidence"}:
                raise ValueError(f"Evaluation case {identifier} has an unknown evidence status.")
            needs_call = status == "ready" and bool(selected_players or selected_passages)
            if type(expected["provider_call"]) is not bool or expected["provider_call"] != needs_call:
                raise ValueError(f"Evaluation case {identifier} has an inconsistent provider-call expectation.")
            if not set(expected["required_player_citations"]) <= set(player_ids) or not set(expected["required_source_citations"]) <= set(document_ids):
                raise ValueError(f"Evaluation case {identifier} requires evidence outside its selection.")
            allowed_statuses = {"answered", "insufficient_evidence", "needs_clarification"}
            if not expected["answer_statuses"] or not set(expected["answer_statuses"]) <= allowed_statuses:
                raise ValueError(f"Evaluation case {identifier} has an invalid expected answer status.")
            evidence = {
                "schema_version": "1", "question": question.strip(),
                "prepared_at": fixture["prepared_at"], "status": status,
                "dataset": copy.deepcopy(fixture["dataset"]),
                "players": selected_players, "passages": selected_passages,
                "retrieval": {"method": "fixed evaluation evidence", "index_status": "not used", "filters": {}},
                "warnings": list(case["warnings"]),
                "limitations": ["Fictional fixed evidence for answer-stage evaluation; retrieval quality is evaluated separately."],
            }
            answers.build_model_input(evidence)
            expanded.append({"id": identifier, "title": case["title"], "evidence": evidence,
                             "expected": copy.deepcopy(expected), "review_questions": list(case["review_questions"])})
        return expanded
    except (OSError, UnicodeError, json.JSONDecodeError, KeyError, TypeError) as error:
        raise ValueError("Could not read a valid answer evaluation fixture.") from error


def check_answer(case: dict, result: dict) -> list[dict]:
    """Check observable contracts; deliberately leave factual correctness ungraded."""
    expected, evidence = case["expected"], case["evidence"]
    used = {identifier for claim in result["claims"] for identifier in claim["citation_ids"]}
    supplied = {item["citation_id"] for field in ("players", "passages") for item in evidence[field]}
    player_ids = {item["player_id"] for item in evidence["players"] if item["citation_id"] in used}
    source_ids = {item["source_document_id"] for item in evidence["passages"] if item["citation_id"] in used}
    checks = {
        "expected_answer_status": result["status"] in expected["answer_statuses"],
        "expected_provider_use": bool(result.get("provider")) == expected["provider_call"],
        "exact_evidence_preserved": result["evidence"] == evidence,
        "citations_are_supplied": used <= supplied,
        "every_claim_has_citations": all(claim["citation_ids"] for claim in result["claims"]),
        "required_players_cited": set(expected["required_player_citations"]) <= player_ids,
        "required_sources_cited": set(expected["required_source_citations"]) <= source_ids,
    }
    return [{"name": name, "passed": bool(passed)} for name, passed in checks.items()]


def evaluate(cases: list[dict], *, live: bool = False, max_calls: int = 3) -> dict:
    """Make no generation calls by default; stop new paid calls after an error."""
    if type(max_calls) is not int or not 1 <= max_calls <= 20:
        raise ValueError("Choose a maximum of one to twenty provider calls.")
    # Validate every case before spending any credits. The evidence determines
    # eligibility; expected outcomes must never control request accounting.
    for case in cases:
        expected_call = case["expected"]["provider_call"]
        if type(expected_call) is not bool or expected_call != _requires_provider(case["evidence"]):
            raise ValueError("Evaluation provider-call expectations do not match the evidence.")
        answers.build_model_input(case["evidence"])
    report = {
        "schema_version": "1", "mode": "live" if live else "offline",
        "created_at": datetime.now(timezone.utc).isoformat(), "model": answers.MODEL,
        "instructions_sha256": hashlib.sha256(answers.INSTRUCTIONS.encode()).hexdigest(),
        "max_provider_calls": max_calls if live else 0, "provider_calls_attempted": 0,
        "review_limit": REVIEW_LIMIT, "cases": [],
    }
    configuration = answers.generation_status() if live else None
    blocked = configuration["message"] if live and not configuration["ready"] else None
    for case in cases:
        record = {**copy.deepcopy(case), "state": "prepared", "answer": None,
                  "latency_ms": None, "provider_call_attempted": False,
                  "mechanical_checks": [], "error": None,
                  "review": {"rating": "unreviewed", "supported_claims": [], "notes": ""}}
        report["cases"].append(record)
        if not live:
            continue
        needs_call = _requires_provider(case["evidence"])
        if needs_call and blocked:
            record.update(state="blocked", error=blocked)
            continue
        if needs_call and report["provider_calls_attempted"] >= max_calls:
            record["state"] = "skipped_call_limit"
            continue
        if needs_call:
            report["provider_calls_attempted"] += 1
            record["provider_call_attempted"] = True
        started = perf_counter()
        try:
            result = answers.generate_grounded_answer(copy.deepcopy(case["evidence"]))
        except answers.AnswerError:
            # The application already provides safe errors; keep reports free of
            # raw transport exceptions or custom provider text as well.
            record.update(state="error", error="Generation failed. Check local configuration, credits and connection; no automatic retry was made.")
            blocked = "Further paid calls stopped after a generation failure."
        else:
            record.update(state="completed", answer=result, mechanical_checks=check_answer(case, result))
        finally:
            record["latency_ms"] = round((perf_counter() - started) * 1000)
    completed = [case for case in report["cases"] if case["state"] == "completed"]
    report["summary"] = {
        "total": len(cases), "completed": len(completed),
        "mechanical_passes": sum(all(check["passed"] for check in case["mechanical_checks"]) for case in completed),
        "awaiting_human_review": len(completed),
        "input_tokens": sum((case["answer"].get("usage") or {}).get("input_tokens", 0) for case in completed),
        "output_tokens": sum((case["answer"].get("usage") or {}).get("output_tokens", 0) for case in completed),
    }
    return report


def write_report(report: dict, directory: Path) -> None:
    """Write private JSON and a script-free HTML view with escaped source text."""
    directory.mkdir(parents=True, exist_ok=False)
    (directory / "report.json").write_text(json.dumps(report, indent=2, ensure_ascii=False, allow_nan=False), encoding="utf-8")
    escape = lambda value: html.escape(str(value), quote=True)
    cards = []
    for case in report["cases"]:
        checks = "".join(f'<li>{escape(item["name"])}: {"pass" if item["passed"] else "FAIL"}</li>' for item in case["mechanical_checks"])
        questions = "".join(f"<li>{escape(question)}</li>" for question in case["review_questions"])
        answer = json.dumps(case["answer"], indent=2, ensure_ascii=False) if case["answer"] else "No answer generated."
        latency = f'{case["latency_ms"]} ms' if case["latency_ms"] is not None else "Not measured"
        cards.append(f'''<article><p class="label">{escape(case["id"])} · {escape(case["state"])}</p>
<h2>{escape(case["title"])}</h2><p>{escape(case["evidence"]["question"])}</p>
<p>Human review: <strong>{escape(case["review"]["rating"])}</strong> · Latency: {escape(latency)}</p>
<p>{escape(case["error"] or "")}</p><ul>{checks}</ul><h3>Review questions</h3><ul>{questions}</ul>
<details><summary>Exact evidence</summary><pre>{escape(json.dumps(case["evidence"], indent=2, ensure_ascii=False))}</pre></details>
<details><summary>Answer, citations and token usage</summary><pre>{escape(answer)}</pre></details></article>''')
    page = f'''<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Touchline · Answer evaluation</title><style>
body{{font:16px/1.6 system-ui,sans-serif;background:#f3f5f1;color:#182c28;max-width:980px;margin:36px auto;padding:0 20px}}
article,header{{background:white;border:1px solid #d9e1d9;border-radius:16px;padding:24px;margin:18px 0}}
h1,h2,h3{{line-height:1.25}}.label{{color:#48675e;font-size:13px}}pre{{white-space:pre-wrap;overflow-wrap:anywhere;font-size:13px}}
summary{{cursor:pointer;padding:10px 0}}li{{margin:6px 0}}</style><header><p class="label">TOUCHLINE / QUALITY REVIEW</p>
<h1>Answer evaluation</h1><p>Mode: {escape(report["mode"])} · Provider calls attempted: {report["provider_calls_attempted"]}</p>
<p>{escape(REVIEW_LIMIT)}</p><p>Fictional fixed evidence isolates answer generation. This does not measure retrieval quality or general football accuracy.</p>
<p>Review claims and limitations against the exact evidence; record findings in the review fields in report.json.</p></header>{"".join(cards)}</html>'''
    (directory / "report.html").write_text(page, encoding="utf-8")


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fixture", type=Path, default=DEFAULT_FIXTURE)
    parser.add_argument("--live", action="store_true", help="Send the selected fictional evidence to OpenAI; uses API credits.")
    parser.add_argument("--max-calls", type=int, default=3, help="Maximum provider calls in a live run, 1-20 (default: 3).")
    parser.add_argument("--case", action="append", default=[], dest="case_ids", help="Run one case ID; repeat to select more cases.")
    arguments = parser.parse_args(argv)
    try:
        cases = load_cases(arguments.fixture)
        if arguments.case_ids:
            unknown = set(arguments.case_ids) - {case["id"] for case in cases}
            if unknown:
                raise ValueError("Unknown evaluation case IDs: " + ", ".join(sorted(unknown)))
            cases = [case for case in cases if case["id"] in arguments.case_ids]
        print("Live evaluation sends fictional questions and selected evidence to OpenAI and uses API credits." if arguments.live else "Offline preparation: no model calls and no answer-quality score.", flush=True)
        report = evaluate(cases, live=arguments.live, max_calls=arguments.max_calls)
        directory = DEFAULT_OUTPUT / (datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ") + "-" + uuid4().hex[:8])
        write_report(report, directory)
    except (ValueError, OSError) as error:
        print(f"Error: {error}", file=sys.stderr)
        return 1
    print(f'Cases: {report["summary"]["total"]}; completed: {report["summary"]["completed"]}; provider calls attempted: {report["provider_calls_attempted"]}.')
    print(f"Review report: {directory / 'report.html'}")
    print(REVIEW_LIMIT)
    failed = any(case["state"] in {"error", "blocked"} or any(not check["passed"] for check in case["mechanical_checks"]) for case in report["cases"])
    return int(failed)


if __name__ == "__main__":
    raise SystemExit(main())
