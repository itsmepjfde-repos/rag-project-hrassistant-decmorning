"""Explore Chroma collections, vector statistics, records, and full embeddings."""

from __future__ import annotations

import json
import math
from collections import Counter
from pathlib import Path
from typing import Any

import chromadb
import numpy as np
import streamlit as st


APP_DIR = Path(__file__).resolve().parent
CHROMA_DIR = Path(__file__).resolve().parents[3] / "chroma_db"
DEFAULT_COLLECTION = "corporate_hr_policy"
NORMALIZED_VECTOR_TOLERANCE = 1e-3
st.set_page_config(
    page_title="Corporate HR Chroma Dashboard",
    page_icon=":bar_chart:",
    layout="wide",
)


@st.cache_data(ttl=30, show_spinner="Loading Chroma collection...")
def load_collection_snapshot(
    chroma_dir: str,
    collection_name: str,
) -> dict[str, Any]:
    path = Path(chroma_dir)
    if not (path / "chroma.sqlite3").is_file():
        raise FileNotFoundError(
            "Chroma database was not found at {}".format(path)
        )

    client = chromadb.PersistentClient(path=str(path))
    collection = client.get_collection(name=collection_name)
    result = collection.get(
        include=["documents", "metadatas", "embeddings"],
    )
    ids = result["ids"]
    documents = result["documents"]
    metadatas = result["metadatas"]
    embeddings = result["embeddings"]

    document_values = documents if documents is not None else [None] * len(ids)
    metadata_values = metadatas if metadatas is not None else [None] * len(ids)
    if embeddings is None:
        embedding_values: list[list[float] | None] = [None] * len(ids)
    else:
        vectors = np.asarray(embeddings, dtype=np.float64)
        if vectors.ndim == 1:
            vectors = vectors.reshape(1, -1)
        embedding_values = [row.tolist() for row in vectors]
        if len(embedding_values) < len(ids):
            embedding_values.extend([None] * (len(ids) - len(embedding_values)))

    records = []
    for index, record_id in enumerate(ids):
        records.append(
            {
                "id": record_id,
                "document": document_values[index],
                "metadata": metadata_values[index] or {},
                "embedding": embedding_values[index],
            }
        )

    collection_metadata = collection.metadata or {}
    configuration = collection.configuration or {}
    hnsw_config = configuration.get("hnsw") or {}

    metadata_fields: Counter[str] = Counter()
    metadata_value_counts: dict[str, Counter[str]] = {
        "chunk_type": Counter(),
        "policy_area": Counter(),
        "heading_1": Counter(),
    }
    token_counts: list[int] = []
    model_names: Counter[str] = Counter()
    missing_documents = 0
    missing_metadata = 0
    missing_embeddings = 0
    vector_dimensions: set[int] = set()
    norms: list[float] = []
    components: list[np.ndarray] = []

    for record in records:
        document = record["document"]
        metadata = record["metadata"]
        vector = record["embedding"]

        if not isinstance(document, str) or not document.strip():
            missing_documents += 1
        if not metadata:
            missing_metadata += 1
        else:
            metadata_fields.update(metadata.keys())
            for key, counts in metadata_value_counts.items():
                value = metadata.get(key)
                if value not in (None, ""):
                    counts[str(value)] += 1
            token_count = metadata.get("token_count")
            if isinstance(token_count, (int, float)):
                token_counts.append(int(token_count))
            model_name = metadata.get("embedding_model")
            if model_name:
                model_names[str(model_name)] += 1

        if vector is None:
            missing_embeddings += 1
            continue

        vector_array = np.asarray(vector, dtype=np.float64)
        vector_dimensions.add(int(vector_array.size))
        if not np.isfinite(vector_array).all():
            continue
        components.append(vector_array)
        norms.append(float(np.linalg.norm(vector_array)))

    component_values = (
        np.concatenate(components) if components else np.asarray([], dtype=np.float64)
    )
    record_count = len(records)

    return {
        "collection_id": str(collection.id),
        "record_count": record_count,
        "records": records,
        "collection_metadata": collection_metadata,
        "configuration": configuration,
        "embedding_model": collection_metadata.get(
            "embedding_model",
            next(iter(model_names), "Not recorded"),
        ),
        "distance_metric": collection_metadata.get(
            "hnsw:space",
            hnsw_config.get("space", "Not recorded"),
        ),
        "dimensions": sorted(vector_dimensions),
        "missing_documents": missing_documents,
        "missing_metadata": missing_metadata,
        "missing_embeddings": missing_embeddings,
        "norm_min": min(norms) if norms else None,
        "norm_mean": float(np.mean(norms)) if norms else None,
        "norm_max": max(norms) if norms else None,
        "zero_vectors": sum(norm <= 1e-12 for norm in norms),
        "non_unit_vectors": sum(
            abs(norm - 1.0) > NORMALIZED_VECTOR_TOLERANCE for norm in norms
        ),
        "component_min": float(component_values.min())
        if component_values.size
        else None,
        "component_mean": float(component_values.mean())
        if component_values.size
        else None,
        "component_max": float(component_values.max())
        if component_values.size
        else None,
        "metadata_fields": dict(sorted(metadata_fields.items())),
        "metadata_value_counts": {
            key: dict(sorted(counter.items()))
            for key, counter in metadata_value_counts.items()
        },
        "token_min": min(token_counts) if token_counts else None,
        "token_mean": float(np.mean(token_counts)) if token_counts else None,
        "token_max": max(token_counts) if token_counts else None,
        "complete_sections": sum(
            bool(record["metadata"].get("section_complete"))
            for record in records
        ),
    }


def display_value(value: Any) -> Any:
    if isinstance(value, (list, dict)):
        return json.dumps(value, ensure_ascii=False)
    return value


def chart_rows(counts: dict[str, int]) -> list[dict[str, Any]]:
    return [
        {"Category": category, "Chunks": count}
        for category, count in sorted(counts.items())
    ]


def render() -> None:
    st.title("Corporate HR Policy — Chroma Dashboard")
    st.caption(
        "Read-only view of collections, stored metadata, embedding statistics, "
        "and complete vectors."
    )
    st.sidebar.code(str(CHROMA_DIR), language=None)

    if st.sidebar.button("Refresh data"):
        load_collection_snapshot.clear()
        st.rerun()

    if not (CHROMA_DIR / "chroma.sqlite3").is_file():
        st.error("Chroma database not found: {}".format(CHROMA_DIR))
        st.stop()

    client = chromadb.PersistentClient(path=str(CHROMA_DIR))
    collection_names = sorted(item.name for item in client.list_collections())
    if not collection_names:
        st.warning("No collections are available in this Chroma database.")
        st.stop()

    default_index = (
        collection_names.index(DEFAULT_COLLECTION)
        if DEFAULT_COLLECTION in collection_names
        else 0
    )
    collection_name = st.sidebar.selectbox(
        "Collection",
        collection_names,
        index=default_index,
    )

    try:
        snapshot = load_collection_snapshot(str(CHROMA_DIR), collection_name)
    except (OSError, RuntimeError, ValueError) as error:
        st.error("Could not read the selected collection: {}".format(error))
        st.stop()

    st.subheader("Collection overview")
    metric_columns = st.columns(5)
    metrics = [
        ("Records", snapshot["record_count"]),
        (
            "Vector dimensions",
            ", ".join(str(value) for value in snapshot["dimensions"]) or "N/A",
        ),
        ("Embedding model", snapshot["embedding_model"]),
        ("Distance metric", snapshot["distance_metric"]),
        ("Sections", snapshot["complete_sections"]),
    ]
    for column, (label, value) in zip(metric_columns, metrics):
        column.metric(label, value)

    st.caption(
        "Collection ID: {} | Database: {}".format(
            snapshot["collection_id"],
            CHROMA_DIR,
        )
    )

    stats_tab, records_tab, metadata_tab = st.tabs(
        ["Statistics", "Records and embeddings", "Collection metadata"]
    )

    with stats_tab:
        if snapshot["record_count"] == 0:
            st.info("This collection is empty.")
        else:
            columns = st.columns(4)
            columns[0].metric("Missing documents", snapshot["missing_documents"])
            columns[1].metric("Missing metadata", snapshot["missing_metadata"])
            columns[2].metric("Missing embeddings", snapshot["missing_embeddings"])
            columns[3].metric("Non-unit vectors", snapshot["non_unit_vectors"])

            st.markdown("#### Embedding vector statistics")
            vector_stats = [
                {
                    "Statistic": "Vector norm",
                    "Minimum": snapshot["norm_min"],
                    "Mean": snapshot["norm_mean"],
                    "Maximum": snapshot["norm_max"],
                },
                {
                    "Statistic": "Component value",
                    "Minimum": snapshot["component_min"],
                    "Mean": snapshot["component_mean"],
                    "Maximum": snapshot["component_max"],
                },
                {
                    "Statistic": "Chunk token count",
                    "Minimum": snapshot["token_min"],
                    "Mean": snapshot["token_mean"],
                    "Maximum": snapshot["token_max"],
                },
            ]
            st.dataframe(vector_stats, hide_index=True, width="stretch")
            st.metric("Zero vectors", snapshot["zero_vectors"])

            left, right = st.columns(2)
            with left:
                st.markdown("#### Chunk types")
                st.bar_chart(
                    chart_rows(snapshot["metadata_value_counts"]["chunk_type"]),
                    x="Category",
                    y="Chunks",
                    horizontal=True,
                )
                st.markdown("#### Policy areas")
                st.bar_chart(
                    chart_rows(snapshot["metadata_value_counts"]["policy_area"]),
                    x="Category",
                    y="Chunks",
                    horizontal=True,
                )
            with right:
                st.markdown("#### Heading 1 distribution")
                st.bar_chart(
                    chart_rows(snapshot["metadata_value_counts"]["heading_1"]),
                    x="Category",
                    y="Chunks",
                    horizontal=True,
                )
                st.markdown("#### Metadata fields")
                st.dataframe(
                    [
                        {"Field": key, "Records with field": value}
                        for key, value in snapshot["metadata_fields"].items()
                    ],
                    hide_index=True,
                    width="stretch",
                )

    with records_tab:
        records = snapshot["records"]
        if not records:
            st.info("This collection has no records.")
        else:
            search = st.text_input(
                "Filter records",
                placeholder="Search chunk ID, content, or metadata",
            ).strip().casefold()
            if search:
                records = [
                    record
                    for record in records
                    if search
                    in json.dumps(record, ensure_ascii=False, default=str).casefold()
                ]

            page_size = st.selectbox(
                "Rows per page",
                [10, 25, 50, 100],
                index=0,
            )
            page_count = max(1, math.ceil(len(records) / page_size))
            page_number = st.number_input(
                "Page",
                min_value=1,
                max_value=page_count,
                value=1,
                step=1,
            )
            start = (int(page_number) - 1) * page_size
            page_records = records[start:start + page_size]

            st.caption(
                "{} matching records; the table includes full stored vectors."
                .format(len(records))
            )
            table_rows = []
            for record in page_records:
                row = {
                    "ID": record["id"],
                    "Document": record["document"] or "",
                }
                row.update(
                    {
                        key: display_value(value)
                        for key, value in record["metadata"].items()
                    }
                )
                vector = record["embedding"]
                row["Embedding"] = (
                    json.dumps(
                        [round(float(value), 6) for value in vector],
                        separators=(",", ":"),
                    )
                    if vector is not None
                    else "Not stored"
                )
                table_rows.append(row)

            st.dataframe(
                table_rows,
                hide_index=True,
                width="stretch",
                height=480,
            )

            if page_records:
                record_by_id = {record["id"]: record for record in records}
                selected_id = st.selectbox(
                    "Inspect a record",
                    [record["id"] for record in page_records],
                    format_func=lambda record_id: "{} — {}".format(
                        record_id,
                        record_by_id[record_id]["metadata"].get(
                            "section_name",
                            "",
                        ),
                    ),
                )
                selected = record_by_id[selected_id]
                detail_metadata, detail_vector = st.columns([1, 2])
                with detail_metadata:
                    st.markdown("#### Document and metadata")
                    st.text(selected["document"] or "")
                    st.json(selected["metadata"])
                with detail_vector:
                    st.markdown("#### Complete embedding")
                    if selected["embedding"] is None:
                        st.warning("No embedding vector is stored for this record.")
                    else:
                        vector_rows = [
                            {
                                "Dimension": index,
                                "Value": float(value),
                            }
                            for index, value in enumerate(selected["embedding"])
                        ]
                        st.dataframe(
                            vector_rows,
                            hide_index=True,
                            width="stretch",
                            height=480,
                        )

    with metadata_tab:
        st.json(snapshot["collection_metadata"])
        st.markdown("#### Collection configuration")
        st.json(snapshot["configuration"])


render()
