# Prompt: Build a read-only Chroma Streamlit dashboard

Act as a Python engineer working in the currently open workspace. Build or update a Streamlit dashboard for inspecting the existing HR policy Chroma database. The dashboard is an operational viewer, not an ingestion tool.

## Discover the project before editing

1. Inspect the workspace for persistent Chroma databases, collection names, existing dashboard code, collection metadata, dependency manifests, and tests.
2. Confirm the selected database and collection from real configuration or by inspecting Chroma. Prefer `corporate_hr_policy` for the HR policy collection only if it exists in the selected database.
3. Do not assume a directory layout, working directory, fixed relative depth, or machine-specific absolute path. Derive defaults from discovered project configuration and expose a clear path override (for example, an environment variable or command-line setting).
4. If the correct database or collection is ambiguous, ask before choosing. Do not create a replacement database or collection just to make the dashboard appear populated.
5. Never display or log secret values. Do not read `.env` files for dashboard display.

## Dashboard requirements

- Connect to Chroma in read-only application behavior: do not create, update, delete, re-embed, or reset collections or records.
- Provide a collection selector for available collections, defaulting to the HR collection when present.
- Show an overview with record count, vector dimensions, embedding model, distance metric, and collection metadata. Derive these values from the actual collection rather than assuming them.
- Include useful data-quality indicators such as missing documents, metadata, and embeddings; vector dimensions and norms; and metadata-field counts. Handle missing or inconsistent values without crashing.
- Provide searchable, paginated record inspection with IDs, full stored text, available metadata, and embedding details. Keep large vectors in a focused record-detail view rather than making them dominate the initial screen.
- Where policy metadata supports it, provide useful summaries or charts for HR fields such as policy area, section, chunk type, or token count. Discover which fields exist and gracefully omit unavailable charts.
- Include a refresh action that invalidates cached collection data. Use a short cache lifetime if caching is needed.
- Handle a missing database, missing collection, empty collection, and unreadable record data with explicit, actionable UI messages.
- Do not add authentication unless requested. For local-only use, document or configure loopback binding (`127.0.0.1`) so an unauthenticated dashboard is not exposed to the network.

## Validation and deliverables

- Follow existing Streamlit and Python conventions and reuse existing dependencies.
- Add focused tests for collection snapshots and edge cases if the project has a test setup. Do not write to the real HR collection in tests.
- Run syntax/type checks and the narrowest relevant tests. If possible, smoke-test the Streamlit health endpoint while bound to loopback, then stop the test server.
- Provide the dashboard, only necessary dependency changes, a launch command that uses discovered configuration, and a concise validation report.
