"""CPU embeddings and a small, rebuildable NumPy index stored on this computer."""

import hashlib
import importlib.util
import json
import logging
import threading
import uuid
from datetime import datetime, timezone
from functools import lru_cache
from importlib.metadata import version, PackageNotFoundError
from pathlib import Path

from pydantic import AwareDatetime, BaseModel, ConfigDict, Field, ValidationError

from fantasy_football_ai_analyst.local_files import process_lock, write_json_atomic


MODEL_NAME = "BAAI/bge-small-en-v1.5"
MODEL_CACHE = Path(".cache/embedding-models")
INDEX_DIRECTORY = Path("data/local/knowledge-index")
INDEX_VERSION = 1
logger = logging.getLogger(__name__)
_build_lock = threading.Lock()


class IndexManifest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    generation: str = Field(pattern=r"^[a-f0-9]{32}$")
    format_version: int
    model_name: str
    built_at: AwareDatetime
    corpus_fingerprint: str
    count: int = Field(gt=0)
    dimensions: int = Field(gt=0)
    vectors_sha256: str
    records_sha256: str
    engine_version: str


def corpus_fingerprint(chunks: list[dict]) -> str:
    # Generation-specific file paths change on every FPL refresh. Text and all
    # evidence metadata still determine whether the vector index is current.
    records = [{key: value for key, value in chunk.items() if key != "source_file"} for chunk in chunks]
    records.sort(key=lambda record: record["document_id"])
    return hashlib.sha256(json.dumps(records, sort_keys=True, ensure_ascii=False).encode()).hexdigest()


def embedding_text(chunk: dict) -> str:
    return f"{chunk.get('title', '')}\n{chunk['text']}"


def embedding_key(chunk: dict) -> str:
    return hashlib.sha256(embedding_text(chunk).encode()).hexdigest()


def _numpy():
    try:
        import numpy
        return numpy
    except ImportError as error:
        raise ValueError('Install local semantic search with: python -m pip install -e ".[semantic]"') from error


@lru_cache(maxsize=1)
def get_model():
    """Normal searches only load existing model files; they never download them."""
    try:
        from fastembed import TextEmbedding
        return TextEmbedding(model_name=MODEL_NAME, cache_dir=str(MODEL_CACHE), threads=2,
                             providers=["CPUExecutionProvider"], local_files_only=True)
    except Exception as error:
        raise ValueError("Local embedding model is unavailable. Install the semantic extra and run 'fpl-analyst prepare-semantic'.") from error


def prepare_model() -> dict:
    """Explicit one-time download. No document or query text leaves the machine."""
    try:
        import ssl
        import httpx
        import truststore
        from fastembed import TextEmbedding
        from huggingface_hub import set_client_factory
        set_client_factory(lambda: httpx.Client(verify=truststore.SSLContext(ssl.PROTOCOL_TLS_CLIENT), follow_redirects=True, timeout=60))
        TextEmbedding(model_name=MODEL_NAME, cache_dir=str(MODEL_CACHE), threads=2,
                      providers=["CPUExecutionProvider"])
        get_model.cache_clear()
        get_model()
    except Exception as error:
        raise ValueError(f"Could not prepare the local embedding model: {error}") from error
    return {"model_name": MODEL_NAME, "cache_directory": str(MODEL_CACHE), "status": "ready"}


def _read_manifest(directory: Path) -> IndexManifest:
    try:
        manifest = IndexManifest.model_validate_json((directory / "current.json").read_text(encoding="utf-8"))
    except (OSError, ValueError, ValidationError) as error:
        raise ValueError("Search index is missing or invalid. Build it with 'fpl-analyst index-knowledge'.") from error
    if manifest.format_version != INDEX_VERSION or manifest.model_name != MODEL_NAME:
        raise ValueError("Search index uses an incompatible format or model. Rebuild the index.")
    if manifest.engine_version != "provided-model":
        try:
            if manifest.engine_version != version("fastembed"):
                raise ValueError("The embedding engine version changed. Rebuild the search index.")
        except PackageNotFoundError as error:
            raise ValueError("Install the semantic extra to use this search index.") from error
    return manifest


def _load_index(directory: Path):
    np = _numpy()
    manifest = _read_manifest(directory)
    folder = directory / manifest.generation
    try:
        records_raw = (folder / "passages.json").read_bytes()
        vectors_path = folder / "vectors.npy"
        if hashlib.sha256(records_raw).hexdigest() != manifest.records_sha256 or hashlib.sha256(vectors_path.read_bytes()).hexdigest() != manifest.vectors_sha256:
            raise ValueError("Search index checksum failed. Rebuild the index.")
        records = json.loads(records_raw)
        vectors = np.load(vectors_path, allow_pickle=False)
        if not isinstance(records, list) or len(records) != manifest.count or not all(isinstance(record, dict) and isinstance(record.get("document_id"), str) and isinstance(record.get("text"), str) for record in records):
            raise ValueError("Search index passage records are invalid.")
        if len({record["document_id"] for record in records}) != len(records):
            raise ValueError("Search index contains duplicate passage IDs.")
        if vectors.shape != (manifest.count, manifest.dimensions) or vectors.dtype != np.float32 or not np.isfinite(vectors).all():
            raise ValueError("Search index vectors are invalid.")
        if not np.allclose(np.linalg.norm(vectors, axis=1), 1, atol=0.001):
            raise ValueError("Search index vectors must have unit length.")
    except (OSError, ValueError, TypeError) as error:
        raise ValueError(f"Could not load search index: {error}") from error
    return manifest, records, vectors


def index_status(chunks: list[dict], *, directory: str | Path = INDEX_DIRECTORY) -> dict:
    directory = Path(directory)
    status = {"status": "missing", "model_name": MODEL_NAME, "passage_count": len(chunks),
              "indexed_passage_count": 0, "dimensions": None, "built_at": None,
              "semantic_installed": importlib.util.find_spec("fastembed") is not None,
              "message": "Build the local search index to enable semantic retrieval."}
    if not (directory / "current.json").exists():
        return status
    try:
        manifest, _, _ = _load_index(directory)
        stale = manifest.corpus_fingerprint != corpus_fingerprint(chunks)
        status.update(status="stale" if stale else "ready", indexed_passage_count=manifest.count,
                      dimensions=manifest.dimensions, built_at=manifest.built_at.isoformat(),
                      message="Sources changed. Rebuild the index; keyword search is available." if stale else "Local semantic search is ready.")
    except ValueError as error:
        status.update(status="invalid", message=str(error))
    return status


def _normalize(vectors):
    np = _numpy()
    vectors = np.asarray(vectors, dtype=np.float32)
    if vectors.ndim != 2 or not vectors.shape[1] or not np.isfinite(vectors).all():
        raise ValueError("The embedding model returned invalid vectors.")
    lengths = np.linalg.norm(vectors, axis=1, keepdims=True)
    if (lengths <= 0).any():
        raise ValueError("The embedding model returned a zero vector.")
    return vectors / lengths


def build_index(chunks: list[dict], *, directory: str | Path = INDEX_DIRECTORY, model=None) -> dict:
    """Reuse unchanged text embeddings, validate all artifacts, then publish once."""
    directory = Path(directory)
    if not chunks:
        raise ValueError("There are no passages to index.")
    if len({chunk["document_id"] for chunk in chunks}) != len(chunks):
        raise ValueError("Duplicate passage IDs cannot be indexed.")
    if not _build_lock.acquire(blocking=False):
        return {"status": "busy", "message": "An index build is already running."}
    try:
        with process_lock(directory / ".build.lock") as acquired:
            if not acquired:
                return {"status": "busy", "message": "An index build is already running."}
            np = _numpy()
            provided_model = model is not None
            model = model or get_model()
            engine_version = "provided-model" if provided_model else version("fastembed")
            reusable = {}
            if (directory / "current.json").exists():
                try:
                    _, old_records, old_vectors = _load_index(directory)
                    reusable = {embedding_key(record): vector for record, vector in zip(old_records, old_vectors)}
                except ValueError as error:
                    logger.warning("Cannot reuse old index vectors: %s", error)
            missing = {embedding_key(chunk): embedding_text(chunk) for chunk in chunks if embedding_key(chunk) not in reusable}
            if missing:
                try:
                    generated = _normalize(list(model.passage_embed(list(missing.values()), batch_size=32)))
                except Exception as error:
                    raise ValueError(f"Embedding generation failed: {error}") from error
                if len(generated) != len(missing):
                    raise ValueError("Embedding model returned the wrong number of vectors.")
                reusable.update(zip(missing, generated))
            vectors = _normalize([reusable[embedding_key(chunk)] for chunk in chunks])
            generation = uuid.uuid4().hex
            folder = directory / generation
            folder.mkdir(parents=True, exist_ok=False)
            np.save(folder / "vectors.npy", vectors, allow_pickle=False)
            write_json_atomic(folder / "passages.json", chunks)
            manifest = IndexManifest(generation=generation, format_version=INDEX_VERSION, model_name=MODEL_NAME,
                                     built_at=datetime.now(timezone.utc), corpus_fingerprint=corpus_fingerprint(chunks),
                                     count=len(chunks), dimensions=vectors.shape[1],
                                     vectors_sha256=hashlib.sha256((folder / "vectors.npy").read_bytes()).hexdigest(),
                                     records_sha256=hashlib.sha256((folder / "passages.json").read_bytes()).hexdigest(),
                                     engine_version=engine_version)
            write_json_atomic(directory / "current.json", manifest.model_dump(mode="json"))
            return {**index_status(chunks, directory=directory), "embedded": len(missing), "reused": len(chunks) - len(missing)}
    except OSError as error:
        raise ValueError(f"Could not save the local search index: {error}") from error
    finally:
        _build_lock.release()


def semantic_scores(chunks: list[dict], query: str, *, directory: str | Path = INDEX_DIRECTORY, model=None) -> dict[str, float]:
    manifest, records, vectors = _load_index(Path(directory))
    if manifest.corpus_fingerprint != corpus_fingerprint(chunks):
        raise ValueError("Sources changed since indexing. Rebuild the index or use keyword search.")
    model = model or get_model()
    try:
        query_vector = _normalize(list(model.query_embed(query)))
    except Exception as error:
        raise ValueError(f"Query embedding failed: {error}") from error
    if query_vector.shape != (1, manifest.dimensions):
        raise ValueError("Query and passage embedding dimensions do not match.")
    scores = vectors @ query_vector[0]
    return {record["document_id"]: float(score) for record, score in zip(records, scores)}
