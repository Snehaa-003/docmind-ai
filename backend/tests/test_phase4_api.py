"""Phase 4 API integration tests: workspaces, documents, SSE chat, and metrics."""

from __future__ import annotations

import json
import uuid
from pathlib import Path

from httpx import ASGITransport, AsyncClient
from pydantic import SecretStr

from app.core.config import Settings
from app.core.container import AppContainer
from app.db.base import Base
from app.db.session import dispose_db, init_db
from app.main import create_app
from tests.test_phase2_ingestion import FakeEmbeddingProvider
from tests.test_phase3_retrieval_rag import FakeLLMProvider, KeywordScoreReranker


def _parse_sse(raw_text: str) -> list[tuple[str, dict]]:
    events: list[tuple[str, dict]] = []
    for block in raw_text.strip().split("\n\n"):
        if not block.strip():
            continue
        ev_name = ""
        data_json = "{}"
        for line in block.splitlines():
            if line.startswith("event:"):
                ev_name = line.split(":", 1)[1].strip()
            elif line.startswith("data:"):
                data_json = line.split(":", 1)[1].strip()
        events.append((ev_name, json.loads(data_json)))
    return events


async def test_full_api_workflow_upload_chat_sse_metrics_delete(tmp_path: Path) -> None:
    cfg = Settings(
        app_env="test",
        log_level="WARNING",
        database_url=f"sqlite+aiosqlite:///{(tmp_path / 'api.db').as_posix()}",
        data_dir=tmp_path / "data",
        embedding_dim=8,
        chunk_size=200,
        chunk_overlap=20,
        reranker_min_score=0.2,
        google_api_key=SecretStr("fake-key"),
    )
    cfg.ensure_directories()

    container = AppContainer(
        cfg,
        llm_provider=FakeLLMProvider(),
        embedding_provider=FakeEmbeddingProvider(),
        reranker=KeywordScoreReranker(),
    )
    app = create_app(cfg, container=container)
    engine = init_db(cfg)
    async with engine.begin() as conn:
        await conn.run_sync(Base.metadata.create_all)

    try:
        async with AsyncClient(
            transport=ASGITransport(app=app),
            base_url="http://testserver",
        ) as client:
            # 1. Create workspace + duplicate slug rejection
            ws_resp = await client.post(
                "/api/v1/workspaces",
                json={"name": "Engineering Notes"},
            )
            assert ws_resp.status_code == 201
            ws_id = ws_resp.json()["id"]

            dup_ws = await client.post(
                "/api/v1/workspaces",
                json={"name": "Engineering Notes"},
            )
            assert dup_ws.status_code == 409

            # 2. Upload document (ASGITransport runs FastAPI BackgroundTasks inline)
            upload_resp = await client.post(
                f"/api/v1/workspaces/{ws_id}/documents",
                files={
                    "file": (
                        "mergesort.txt",
                        b"Merge sort uses O(n) auxiliary space and O(n log n) time.",
                        "text/plain",
                    )
                },
            )
            assert upload_resp.status_code == 202
            doc_id = upload_resp.json()["document"]["id"]

            # Poll document -> READY
            doc_get = await client.get(f"/api/v1/workspaces/{ws_id}/documents/{doc_id}")
            assert doc_get.status_code == 200
            assert doc_get.json()["status"] == "ready"
            assert doc_get.json()["chunk_count"] == 1

            # Duplicate file rejected
            dup_doc = await client.post(
                f"/api/v1/workspaces/{ws_id}/documents",
                files={
                    "file": (
                        "mergesort_dup.txt",
                        b"Merge sort uses O(n) auxiliary space and O(n log n) time.",
                        "text/plain",
                    )
                },
            )
            assert dup_doc.status_code == 409

            # Unsupported extension rejected
            bad_doc = await client.post(
                f"/api/v1/workspaces/{ws_id}/documents",
                files={"file": ("virus.exe", b"MZ", "application/octet-stream")},
            )
            assert bad_doc.status_code == 422

            # Workspace detail reflects ready doc & chunk counts
            ws_detail = await client.get(f"/api/v1/workspaces/{ws_id}")
            assert ws_detail.status_code == 200
            assert ws_detail.json()["ready_document_count"] == 1
            assert ws_detail.json()["chunk_count"] == 1

            # 3. Create chat session & run non-streaming turn
            sess_resp = await client.post(
                f"/api/v1/workspaces/{ws_id}/sessions",
                json={},
            )
            assert sess_resp.status_code == 201
            session_id = sess_resp.json()["id"]

            turn_resp = await client.post(
                f"/api/v1/workspaces/{ws_id}/sessions/{session_id}/chat",
                json={
                    "query": "Merge sort space complexity",
                    "stream": False,
                },
            )
            assert turn_resp.status_code == 200
            turn_data = turn_resp.json()
            assert turn_data["assistant_message"]["content"] == (
                "Merge sort uses O(n) auxiliary space [1]."
            )
            assert len(turn_data["assistant_message"]["citations"]) == 1

            # 4. Run SSE streaming follow-up turn
            sse_resp = await client.post(
                f"/api/v1/workspaces/{ws_id}/sessions/{session_id}/chat",
                json={
                    "query": "What about its auxiliary space?",
                    "document_ids": [doc_id],
                    "stream": True,
                },
            )
            assert sse_resp.status_code == 200
            assert sse_resp.headers["content-type"].startswith("text/event-stream")
            parsed_events = _parse_sse(sse_resp.text)
            names = [name for name, _ in parsed_events]
            assert names[0] == "citations"
            assert "token" in names
            assert names[-2] == "metrics"
            assert names[-1] == "done"

            # Messages persisted (2 user + 2 assistant = 4)
            msgs_resp = await client.get(
                f"/api/v1/workspaces/{ws_id}/sessions/{session_id}/messages"
            )
            assert msgs_resp.status_code == 200
            assert len(msgs_resp.json()) == 4

            # Session auto-titled from first query
            sessions_resp = await client.get(f"/api/v1/workspaces/{ws_id}/sessions")
            assert sessions_resp.json()[0]["title"] == "Merge sort space complexity"

            # 5. Metrics summary
            metrics_resp = await client.get(f"/api/v1/workspaces/{ws_id}/metrics/summary")
            assert metrics_resp.status_code == 200
            m_data = metrics_resp.json()
            assert m_data["query_count"] == 2
            assert m_data["total_input_tokens"] == 300
            assert m_data["total_output_tokens"] == 21

            # 6. Delete document & verify vector count = 0
            del_doc = await client.delete(f"/api/v1/workspaces/{ws_id}/documents/{doc_id}")
            assert del_doc.status_code == 204
            assert await container.faiss_store.count(uuid.UUID(ws_id)) == 0

            # 7. Delete workspace
            del_ws = await client.delete(f"/api/v1/workspaces/{ws_id}")
            assert del_ws.status_code == 204
            assert (await client.get(f"/api/v1/workspaces/{ws_id}")).status_code == 404
    finally:
        await dispose_db()
