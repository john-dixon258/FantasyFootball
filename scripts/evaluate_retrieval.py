"""Compare the real local model with keyword search on fictional evidence.

Run from the project root: python scripts/evaluate_retrieval.py
This is a small regression evaluation, not a claim of general search accuracy.
"""

import json
from datetime import date
from pathlib import Path
from tempfile import TemporaryDirectory

from fantasy_football_ai_analyst.knowledge import load_knowledge
from fantasy_football_ai_analyst.research import retrieve
from fantasy_football_ai_analyst.semantic import build_index


def evaluate() -> dict:
    fixture = json.loads(Path("tests/fixtures/retrieval_eval.json").read_text(encoding="utf-8"))
    with TemporaryDirectory(dir=".cache") as temporary:
        folder = Path(temporary)
        bootstrap = folder / "bootstrap.json"
        articles = folder / "articles.json"
        bootstrap.write_text(json.dumps({"elements": fixture["players"], "teams": [{"id": 1, "name": "Example FC"}]}), encoding="utf-8")
        articles.write_text(json.dumps([{"document_id": entry["id"], "title": entry["title"], "text": entry["text"],
            "source_name": "Example FC", "source_url": "https://example.org/" + entry.get("canonical_id", entry["id"]),
            "published_at": entry["date"], "player_names": entry["names"]} for entry in fixture["documents"]]), encoding="utf-8")
        documents, players = load_knowledge(bootstrap, article_files=[articles])
        build_index(documents, directory=folder / "index")
        reports = {}
        for mode in ["keyword", "semantic", "hybrid"]:
            cases = []
            for case in fixture["cases"]:
                result = retrieve(documents, players, case["query"], mode=mode, limit=3, index_directory=folder / "index",
                                  since=date.fromisoformat(case["since"]) if case.get("since") else None)
                ids = list(dict.fromkeys(entry["source_document_id"] for entry in result["results"]))
                expected = set(case["expected"])
                forbidden = set(case.get("forbidden", [])) & set(ids)
                passed = (expected <= set(ids) if expected else not ids) and not forbidden
                cases.append({"query": case["query"], "expected": case["expected"], "found": ids,
                              "scores": [{"id": entry["source_document_id"], "similarity": entry["similarity"], "topic_similarity": entry.get("topic_similarity")} for entry in result["results"]],
                              "passed": bool(passed), "forbidden_results": sorted(forbidden),
                              "recall_at_3": len(expected & set(ids)) / len(expected) if expected else None})
            positives = [entry["recall_at_3"] for entry in cases if entry["recall_at_3"] is not None]
            reports[mode] = {"passed": sum(entry["passed"] for entry in cases), "total": len(cases),
                             "mean_recall_at_3": sum(positives) / len(positives), "cases": cases}
        return {"fixture": fixture["description"], "reports": reports}


if __name__ == "__main__":
    Path(".cache").mkdir(exist_ok=True)
    result = evaluate()
    Path(".cache/retrieval-evaluation.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    for mode, report in result["reports"].items():
        print(f"{mode}: {report['passed']}/{report['total']} cases; mean recall@3 {report['mean_recall_at_3']:.3f}")
        for case in report["cases"]:
            if not case["passed"]:
                print("  Failed:", case["query"], case["scores"])
    print("Detailed results: .cache/retrieval-evaluation.json")
