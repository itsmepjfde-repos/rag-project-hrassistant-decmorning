"""Embed chunk JSON with MiniLM and upsert it into a persistent Chroma collection."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Optional, Sequence

import chromadb
from sentence_transformers import SentenceTransformer


APP_DIR = Path(__file__).resolve().parent
DEFAULT_INPUT = APP_DIR / "Corporate_HR_Policy_chunks.json"
DEFAULT_CHROMA_DIR = Path(__file__).resolve().parents[3] / "chroma_db"
DEFAULT_COLLECTION = "corporate_hr_policy"
MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"
EXPECTED_DIMENSION = 384
BATCH_SIZE = 32


def load_chunks(input_file: Path) -> list[dict[str, Any]]:
    if not input_file.is_file():
        raise FileNotFoundError("Chunk JSON file not found: {}".format(input_file))

    chunks: Any = json.loads(input_file.read_text(encoding="utf-8-sig"))
    if not isinstance(chunks, list) or not chunks:
        raise ValueError("Chunk JSON must contain a non-empty array.")

    seen_ids: set[str] = set()
    for index, chunk in enumerate(chunks, start=1):
        if not isinstance(chunk, dict):
            raise ValueError("Chunk {} must be a JSON object.".format(index))

        chunk_id = chunk.get("chunk_id")
        content = chunk.get("content")
        if not isinstance(chunk_id, str) or not chunk_id.strip():
            raise ValueError("Chunk {} has no valid chunk_id.".format(index))
        if chunk_id in seen_ids:
            raise ValueError("Duplicate chunk_id: {}".format(chunk_id))
        if not isinstance(content, str) or not content.strip():
            raise ValueError("Chunk {} has no valid content.".format(index))
        seen_ids.add(chunk_id)

        for key, value in chunk.items():
            if key == "content":
                continue
            if value is None or not isinstance(value, (str, int, float, bool, list)):
                raise ValueError(
                    "Chunk {} has unsupported metadata value for '{}'.".format(
                        index,
                        key,
                    )
                )
            if isinstance(value, list) and not all(
                isinstance(item, (str, int, float, bool)) for item in value
            ):
                raise ValueError(
                    "Chunk {} metadata '{}' must be a flat list of scalars.".format(
                        index,
                        key,
                    )
                )
    return chunks


def get_collection(
    chroma_dir: Path,
    collection_name: str,
) -> chromadb.Collection:
    client = chromadb.PersistentClient(path=str(chroma_dir))
    collection_names = {collection.name for collection in client.list_collections()}

    if collection_name in collection_names:
        collection = client.get_collection(name=collection_name)
        metadata = collection.metadata or {}
        if metadata.get("hnsw:space") != "cosine":
            raise ValueError(
                "Existing collection '{}' must use cosine distance.".format(
                    collection_name
                )
            )
        stored_model = metadata.get("embedding_model")
        if stored_model != MODEL_NAME:
            raise ValueError(
                "Existing collection '{}' uses embedding model {!r}; expected {!r}."
                .format(collection_name, stored_model, MODEL_NAME)
            )
        return collection

    return client.create_collection(
        name=collection_name,
        metadata={
            "hnsw:space": "cosine",
            "embedding_model": MODEL_NAME,
        },
    )


def embed_and_upsert(
    chunks: Sequence[dict[str, Any]],
    collection: chromadb.Collection,
) -> int:
    model = SentenceTransformer(MODEL_NAME)
    model_dimension = model.get_embedding_dimension()
    if model_dimension != EXPECTED_DIMENSION:
        raise ValueError(
            "Model returned {} dimensions; expected {}.".format(
                model_dimension,
                EXPECTED_DIMENSION,
            )
        )

    if collection.count():
        existing = collection.get(limit=1, include=["embeddings"])
        stored_embeddings = existing.get("embeddings")
        if stored_embeddings is None or len(stored_embeddings) == 0:
            raise ValueError("Existing collection has no readable embeddings.")
        stored_dimension = len(stored_embeddings[0])
        if stored_dimension != model_dimension:
            raise ValueError(
                "Existing collection has {}-dimensional vectors; model emits {}."
                .format(stored_dimension, model_dimension)
            )

    texts = [str(chunk["content"]).strip() for chunk in chunks]
    embeddings = model.encode(
        texts,
        batch_size=BATCH_SIZE,
        convert_to_numpy=True,
        normalize_embeddings=True,
        show_progress_bar=True,
    )

    collection.upsert(
        ids=[str(chunk["chunk_id"]) for chunk in chunks],
        documents=texts,
        embeddings=embeddings.tolist(),
        metadatas=[
            {key: value for key, value in chunk.items() if key != "content"}
            for chunk in chunks
        ],
    )
    return len(chunks)


def verify_upsert(
    chunks: Sequence[dict[str, Any]],
    collection: chromadb.Collection,
) -> None:
    ids = [str(chunk["chunk_id"]) for chunk in chunks]
    result = collection.get(
        ids=ids,
        include=["documents", "metadatas", "embeddings"],
    )
    found_ids = set(result["ids"])
    missing_ids = set(ids) - found_ids
    if missing_ids:
        raise RuntimeError(
            "Chroma is missing {} upserted chunk IDs.".format(len(missing_ids))
        )

    documents = result["documents"]
    metadatas = result["metadatas"]
    embeddings = result["embeddings"]
    stored_documents = dict(zip(result["ids"], documents if documents is not None else []))
    stored_metadata = dict(zip(result["ids"], metadatas if metadatas is not None else []))
    stored_embeddings = dict(zip(result["ids"], embeddings if embeddings is not None else []))

    for chunk in chunks:
        chunk_id = str(chunk["chunk_id"])
        if stored_documents.get(chunk_id) != str(chunk["content"]).strip():
            raise RuntimeError(
                "Stored document text does not match chunk '{}'.".format(chunk_id)
            )
        expected_metadata = {
            key: value for key, value in chunk.items() if key != "content"
        }
        if stored_metadata.get(chunk_id) != expected_metadata:
            raise RuntimeError(
                "Stored metadata does not match chunk '{}'.".format(chunk_id)
            )
        embedding = stored_embeddings.get(chunk_id)
        if embedding is None or len(embedding) != EXPECTED_DIMENSION:
            raise RuntimeError(
                "Stored embedding has an unexpected dimension for '{}'.".format(
                    chunk_id
                )
            )


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Embed chunks with MiniLM and upsert them to Chroma."
    )
    parser.add_argument(
        "--input",
        type=Path,
        default=DEFAULT_INPUT,
        help="Chunk JSON file (default: Corporate_HR_Policy_chunks.json).",
    )
    parser.add_argument(
        "--chroma-dir",
        type=Path,
        default=DEFAULT_CHROMA_DIR,
        help="Persistent Chroma directory.",
    )
    parser.add_argument(
        "--collection",
        default=DEFAULT_COLLECTION,
        help="Destination collection (default: corporate_hr_policy).",
    )
    return parser.parse_args(argv)


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = parse_args(argv)
    try:
        chunks = load_chunks(args.input)
        collection = get_collection(args.chroma_dir, args.collection)
        count = embed_and_upsert(chunks, collection)
        verify_upsert(chunks, collection)
    except (OSError, ValueError, RuntimeError) as error:
        print("Error: {}".format(error), file=sys.stderr)
        return 1

    print(
        "Upserted and verified {} chunks in collection '{}' ({} total) at {}."
        .format(
            count,
            collection.name,
            collection.count(),
            args.chroma_dir.resolve(),
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
