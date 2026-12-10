"""Vector mechanics use deterministic fake embeddings; no model downloads."""

import importlib.util
import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from fantasy_football_ai_analyst import semantic


class FakeModel:
    def __init__(self):
        self.embedded = 0

    def passage_embed(self, texts, **kwargs):
        self.embedded += len(texts)
        for text in texts:
            yield [1, 0, 0] if "training" in text else [0, 1, 0] if "fixture" in text else [0, 0, 1]

    def query_embed(self, query):
        yield [1, 0, 0] if "ready" in query else [0, 1, 0]


def passages():
    return [{"document_id": "training", "source_document_id": "one", "title": "Training", "text": "The player returned to training.", "published_at": "2026-12-10T12:00:00Z"},
            {"document_id": "fixtures", "source_document_id": "two", "title": "Schedule", "text": "The fixture schedule is available.", "published_at": None}]


@unittest.skipUnless(importlib.util.find_spec("numpy"), "Install the semantic extra for vector tests")
class VectorIndexTests(unittest.TestCase):
    def setUp(self):
        directory = TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.directory = Path(directory.name)
        self.documents = passages()
        self.model = FakeModel()

    def build(self, documents=None, model=None):
        return semantic.build_index(documents if documents is not None else self.documents,
                                    directory=self.directory, model=model or self.model)

    def test_persistence_and_local_cosine_similarity(self):
        result = self.build()
        self.assertEqual(result["status"], "ready")
        self.assertEqual(result["dimensions"], 3)
        self.assertEqual(result["embedded"], 2)
        scores = semantic.semantic_scores(self.documents, "Is he ready?", directory=self.directory, model=self.model)
        self.assertAlmostEqual(scores["training"], 1)
        self.assertAlmostEqual(scores["fixtures"], 0)

    def test_unchanged_embeddings_are_reused_when_metadata_changes(self):
        self.build()
        self.documents[0]["published_at"] = "2026-12-11T12:00:00Z"
        self.assertEqual(semantic.index_status(self.documents, directory=self.directory)["status"], "stale")
        result = self.build()
        self.assertEqual(result["embedded"], 0)
        self.assertEqual(result["reused"], 2)
        self.assertEqual(self.model.embedded, 2)

    def test_text_additions_deletions_and_model_changes_invalidate_the_index(self):
        self.build()
        changed = [{**self.documents[0], "text": "Changed training report."}]
        with self.assertRaisesRegex(ValueError, "Sources changed"):
            semantic.semantic_scores(changed, "ready", directory=self.directory, model=self.model)
        self.assertEqual(semantic.index_status(changed, directory=self.directory)["status"], "stale")
        pointer = self.directory / "current.json"
        payload = json.loads(pointer.read_text()); payload["model_name"] = "different/model"
        pointer.write_text(json.dumps(payload), encoding="utf-8")
        self.assertEqual(semantic.index_status(self.documents, directory=self.directory)["status"], "invalid")

    def test_changed_file_paths_alone_do_not_invalidate_embeddings(self):
        self.build()
        changed = [{**entry, "source_file": "new-generation/bootstrap.json"} for entry in self.documents]
        self.assertEqual(semantic.index_status(changed, directory=self.directory)["status"], "ready")

    def test_corrupt_artifacts_are_reported_without_using_them(self):
        self.build()
        pointer = json.loads((self.directory / "current.json").read_text())
        path = self.directory / pointer["generation"] / "vectors.npy"
        path.write_bytes(b"corrupt")
        self.assertEqual(semantic.index_status(self.documents, directory=self.directory)["status"], "invalid")
        with self.assertRaises(ValueError):
            semantic.semantic_scores(self.documents, "ready", directory=self.directory, model=self.model)

    def test_failed_publication_keeps_the_previous_index(self):
        self.build()
        pointer = self.directory / "current.json"
        previous = pointer.read_bytes()
        writer = semantic.write_json_atomic
        def fail(path, payload):
            if path.name == "current.json":
                raise ValueError("Cannot publish")
            writer(path, payload)
        with patch.object(semantic, "write_json_atomic", side_effect=fail), self.assertRaisesRegex(ValueError, "Cannot publish"):
            self.build([{**entry, "published_at": None} for entry in self.documents])
        self.assertEqual(pointer.read_bytes(), previous)
        self.assertEqual(semantic.index_status(self.documents, directory=self.directory)["status"], "ready")

    def test_invalid_vectors_and_query_dimensions_fail_explicitly(self):
        class BadModel(FakeModel):
            def passage_embed(self, texts, **kwargs):
                yield from [[0, 0, 0] for _ in texts]
        with self.assertRaisesRegex(ValueError, "zero vector"):
            self.build(model=BadModel())
        self.build()
        with patch.object(self.model, "query_embed", return_value=[[1, 0]]), self.assertRaisesRegex(ValueError, "dimensions"):
            semantic.semantic_scores(self.documents, "ready", directory=self.directory, model=self.model)

    def test_empty_duplicate_or_concurrent_builds_are_rejected(self):
        for documents in [[], self.documents * 2]:
            with self.assertRaises(ValueError):
                self.build(documents)
        with semantic._build_lock:
            self.assertEqual(self.build()["status"], "busy")


if __name__ == "__main__":
    unittest.main()
