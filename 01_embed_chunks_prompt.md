# Prompt: Build the HR chunk-to-Chroma embedding pipeline

Act as a Python engineer working in the currently open workspace. Build or update a reliable command-line pipeline that loads already-chunked HR policy data, embeds it, and stores the records in a persistent Chroma collection.

## Discover the project before editing

1. Inspect the workspace for chunk data, existing embedding/indexing code, Chroma configuration or databases, dependency manifests, and tests.
2. Read the actual chunk schema and existing collection metadata before choosing an embedding model, vector dimension, distance metric, or metadata mapping.
3. If there are multiple plausible source files, databases, or collections, ask which one to use rather than guessing.
4. Do not assume a directory layout, working directory, fixed relative depth, or machine-specific absolute path. Derive defaults from discovered files or explicit configuration, and provide appropriate command-line or environment-variable overrides.
5. Never read or print secret values. If environment configuration is needed, report only variable names and whether required values are configured.

## Required behavior

- Accept a non-empty JSON array of chunk objects. Use the actual discovered schema; for the current HR format, each chunk has a stable `chunk_id`, text in `content`, and additional scalar or flat-list metadata.
- Validate the input before writing: reject invalid JSON, empty content, missing or duplicate IDs, malformed records, and metadata types unsupported by Chroma. Report the offending record/field clearly.
- Generate embeddings with the model already used by the target collection. For the existing HR index, verify the recorded model before using `sentence-transformers/all-MiniLM-L6-v2` (384 dimensions); do not silently mix embedding models or dimensions.
- Use the collection's configured distance metric; the existing HR collection uses cosine distance. Preserve embedding normalization behavior expected by the existing index.
- Connect to persistent Chroma using discovered/configured paths. Use the existing HR collection name `corporate_hr_policy` only when confirmed appropriate for the selected database; otherwise use explicit configuration.
- Store IDs, documents, embeddings, and all supported metadata. Use an idempotent upsert so reruns update matching IDs without deleting unrelated records.
- Never reset, drop, or recreate a populated collection as a shortcut. Validate existing collection metadata and vector dimensions before writing; stop with an actionable error on incompatibility.
- After writing, read the records back and verify the IDs, content, metadata, and vector dimensions. Print a concise success summary including the input count, collection count, and resolved database location, but not policy contents or secrets.
- Return a non-zero process exit code and a clear error message on failure. Do not hide errors behind broad exception handling.

## Validation and deliverables

- Follow the repository's existing Python style and dependency-management conventions.
- Add focused tests for invalid input, duplicate IDs, collection/model mismatch, and successful upsert verification where practical. Prefer a temporary Chroma database for tests; do not mutate the real HR collection during tests.
- Run the narrowest relevant tests and syntax/type checks available.
- Provide the ingestion script, only the necessary dependency changes, usage examples based on discovered paths/configuration, and a brief report of validation results.
