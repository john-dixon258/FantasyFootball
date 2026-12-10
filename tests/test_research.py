"""Corpus integration, identities and source filters using fictional articles."""

import json
import unittest
from datetime import date
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from fantasy_football_ai_analyst import knowledge, research


class ResearchTests(unittest.TestCase):
    def setUp(self):
        directory = TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.directory = Path(directory.name)
        self.bootstrap = self.directory / "bootstrap.json"
        self.payload = {"teams": [{"id": 1, "name": "Example FC"}], "elements": [
            {"id": 1, "first_name": "Leon", "second_name": "Vale", "web_name": "L. Vale", "team": 1},
            {"id": 2, "first_name": "Aaron", "second_name": "Vale", "web_name": "A. Vale", "team": 1},
            {"id": 3, "first_name": "Oliver", "second_name": "North", "team": 1},
        ]}
        self.bootstrap.write_text(json.dumps(self.payload), encoding="utf-8")
        self.articles = self.directory / "articles.json"
        self.notes = [{"document_id": "leon", "title": "Leon Vale training", "text": "Leon Vale returned to full training and is available on Saturday.",
                       "source_name": "Example FC", "source_url": "https://example.org/news/leon", "published_at": "2026-12-10T12:00:00Z"},
                      {"document_id": "aaron", "title": "Aaron Vale injury", "text": "Aaron Vale is unavailable because of an ankle injury.",
                       "source_name": "Example FC", "source_url": "https://example.org/news/aaron", "published_at": "2026-11-01T12:00:00Z"}]
        self.articles.write_text(json.dumps(self.notes), encoding="utf-8")
        self.stop = patch.object(knowledge, "get_stop_words", return_value=frozenset({"any", "updates", "on", "is", "the", "a", "has", "he", "for", "to", "who"}))
        self.stop.start(); self.addCleanup(self.stop.stop)

    def load(self):
        return knowledge.load_knowledge(self.bootstrap, article_files=[self.articles])

    def search(self, query, **kwargs):
        documents, players = self.load()
        return research.retrieve(documents, players, query, index_directory=self.directory / "index", **kwargs)

    def test_articles_are_connected_and_player_attribution_is_preserved(self):
        result = self.search("Any updates on Leon Vale?")
        self.assertEqual([entry["source_document_id"] for entry in result["results"]], ["leon"])
        self.assertEqual(result["results"][0]["source_type"], "club_article")
        self.assertEqual(result["results"][0]["club_id"], 1)
        self.assertEqual(result["results"][0]["published_at"], "2026-12-10T12:00:00Z")

    def test_dates_filter_before_ranking_and_exclude_unknown_dates(self):
        result = self.search("Aaron Vale injury", since=date(2026, 12, 1))
        self.assertEqual(result["results"], [])
        self.notes[1].pop("published_at")
        self.articles.write_text(json.dumps(self.notes), encoding="utf-8")
        self.assertEqual(self.search("Aaron Vale injury", since=date(2026, 12, 1))["results"], [])
        self.assertTrue(self.search("Aaron Vale injury")["results"])

    def test_name_only_match_cannot_supply_unrelated_contract_evidence(self):
        self.assertEqual(self.search("Has Leon Vale signed a new contract?")["results"], [])
        self.assertEqual(self.search("Any injury news for Oliver North?")["results"], [])
        self.assertEqual(self.search("Any injury news for Harvey Unknown?")["results"], [])

    def test_ambiguous_surname_is_visible(self):
        result = self.search("Any updates on Vale?")
        self.assertEqual(set(result["matched_players"]), {"Leon Vale", "Aaron Vale"})
        self.assertIn("ambiguous", " ".join(result["warnings"]))

    def test_duplicate_urls_are_removed_but_shared_page_urls_keep_distinct_articles(self):
        self.notes.append({**self.notes[0], "document_id": "duplicate"})
        self.articles.write_text(json.dumps(self.notes), encoding="utf-8")
        documents, _ = self.load()
        self.assertEqual(sum(entry["source_type"] == "club_article" for entry in documents), 2)
        for entry in self.notes[:2]:
            entry["source_url"] = "https://example.org/news/__data.json"
        self.notes = self.notes[:2]
        self.articles.write_text(json.dumps(self.notes), encoding="utf-8")
        documents, _ = self.load()
        self.assertEqual(sum(entry["source_type"] == "club_article" for entry in documents), 2)

    def test_other_team_content_is_filtered_explicitly(self):
        self.notes[0]["title"] = "Academy: Leon Vale training"
        self.articles.write_text(json.dumps(self.notes), encoding="utf-8")
        self.assertEqual(self.search("Leon Vale training")["results"], [])
        self.assertTrue(self.search("Leon Vale training", scope="all")["results"])

    def test_source_changes_invalidate_the_cached_corpus(self):
        first, _ = research.load_research_corpus(self.bootstrap, notes_file=None, articles=[self.articles])
        self.notes[0]["text"] += " A longer updated report was published."
        self.articles.write_text(json.dumps(self.notes), encoding="utf-8")
        second, _ = research.load_research_corpus(self.bootstrap, notes_file=None, articles=[self.articles])
        self.assertNotEqual(first, second)

    def test_semantic_mode_needs_a_valid_index_and_auto_reports_fallback(self):
        with self.assertRaises(ValueError):
            self.search("Leon Vale training", mode="semantic")
        result = self.search("Leon Vale training")
        self.assertIn("keyword", result["retrieval_method"])
        self.assertIn("Using keyword", " ".join(result["warnings"]))

    def test_player_links_are_checked_per_passage_in_a_multi_player_article(self):
        self.notes = [{**self.notes[0], "title": "Team training report",
                       "text": "Leon Vale missed training. " * 25 + "Aaron Vale completed full training. " * 50}]
        self.articles.write_text(json.dumps(self.notes), encoding="utf-8")
        documents, players = self.load()
        article_chunks = [entry for entry in documents if entry["source_type"] == "club_article"]
        self.assertGreater(len(article_chunks), 1)
        leon_chunks = [entry for entry in article_chunks if "Leon Vale" in entry["player_names"]]
        self.assertTrue(leon_chunks)
        self.assertTrue(all("Leon Vale" in entry["text"] for entry in leon_chunks))
        self.assertTrue(any("Leon Vale" not in entry["player_names"] for entry in article_chunks))

    def test_date_boundary_compares_actual_utc_instants(self):
        self.notes[0]["published_at"] = "2026-12-01T00:30:00+01:00"
        self.articles.write_text(json.dumps(self.notes), encoding="utf-8")
        self.assertEqual(self.search("Leon Vale training", since=date(2026, 12, 1))["results"], [])

    def test_capitalized_football_concepts_are_not_mistaken_for_player_names(self):
        documents, players = self.load()
        self.assertFalse(research._unknown_person("What are Expected Goals?", players))
        self.assertFalse(research._unknown_person("Tell me about Example FC", players))
        self.assertTrue(research._unknown_person("Any injury news for Harvey Unknown?", players))


if __name__ == "__main__":
    unittest.main()
