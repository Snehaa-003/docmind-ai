"""RAGAS evaluation runner for DocMind AI."""

from __future__ import annotations

import argparse
import asyncio
import json
import sys
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from google import genai
from ragas import EvaluationDataset, SingleTurnSample, evaluate
from ragas.embeddings import GoogleEmbeddings
from ragas.llms import llm_factory
from ragas.metrics.collections import (
    AnswerRelevancy,
    ContextPrecision,
    ContextRecall,
    Faithfulness,
)

# Allow running directly from repo root or evals/
BACKEND_DIR = Path(__file__).resolve().parents[1] / "backend"
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from app.core.auth import ensure_default_user  # noqa: E402
from app.core.config import Settings, get_settings  # noqa: E402
from app.core.container import AppContainer  # noqa: E402
from app.db.base import Base  # noqa: E402
from app.db.models import EvalRun, Workspace  # noqa: E402
from app.db.session import dispose_db, get_session_factory, init_db  # noqa: E402


@dataclass(frozen=True)
class GoldenSample:
    question: str
    ground_truth: str
    expected_sources: list[str]


def load_golden_dataset(dataset_path: Path) -> list[GoldenSample]:
    samples: list[GoldenSample] = []
    for line in dataset_path.read_text(encoding="utf-8").splitlines():
        stripped = line.strip()
        if not stripped:
            continue
        item = json.loads(stripped)
        samples.append(
            GoldenSample(
                question=item["question"],
                ground_truth=item["ground_truth"],
                expected_sources=item.get("expected_sources", []),
            )
        )
    return samples


def build_ragas_metrics(
    *,
    api_key: str,
    llm_model: str,
    embedding_model: str,
) -> tuple[list[Any], Any, Any]:
    client = genai.Client(api_key=api_key)
    ragas_llm = llm_factory(llm_model, provider="google", client=client)
    ragas_emb = GoogleEmbeddings(client=client, model=embedding_model)
    metrics = [
        Faithfulness(llm=ragas_llm),
        AnswerRelevancy(llm=ragas_llm, embeddings=ragas_emb),
        ContextPrecision(llm=ragas_llm),
        ContextRecall(llm=ragas_llm),
    ]
    return metrics, ragas_llm, ragas_emb


async def collect_rag_samples(
    settings: Settings,
    *,
    golden: list[GoldenSample],
    docs_dir: Path,
) -> tuple[list[SingleTurnSample], list[dict]]:
    settings.ensure_directories()
    engine = init_db(settings)
    async with engine.begin() as conn:
        await conn.run_sync(Base.metadata.create_all)

    container = AppContainer(settings)
    ingestion = container.get_ingestion_pipeline()
    rag = container.get_rag_pipeline()
    factory = get_session_factory()

    samples: list[SingleTurnSample] = []
    details: list[dict] = []

    try:
        async with factory() as db:
            user = await ensure_default_user(db, settings)
            ws = Workspace(
                owner_id=user.id,
                name="RAGAS Eval Workspace",
                slug=f"ragas-eval-{uuid.uuid4().hex[:8]}",
                embedding_model=settings.embedding_model,
                embedding_dim=settings.embedding_dim,
            )
            db.add(ws)
            await db.commit()
            await db.refresh(ws)

            for file_path in sorted(docs_dir.iterdir()):
                if not file_path.is_file():
                    continue
                doc = await ingestion.stage_upload(
                    db,
                    workspace_id=ws.id,
                    filename=file_path.name,
                    content_type=None,
                    raw_bytes=file_path.read_bytes(),
                )
                await ingestion.process_document(db, doc.id)

            for item in golden:
                res = await rag.run(db, workspace_id=ws.id, query=item.question)
                contexts = [c.content for c in res.chunks]
                samples.append(
                    SingleTurnSample(
                        user_input=item.question,
                        retrieved_contexts=contexts,
                        response=res.answer,
                        reference=item.ground_truth,
                    )
                )
                details.append(
                    {
                        "question": item.question,
                        "answer": res.answer,
                        "retrieved_sources": [c.filename for c in res.chunks],
                        "expected_sources": item.expected_sources,
                        "timings_ms": res.timings_ms,
                    }
                )
    finally:
        await dispose_db()

    return samples, details


async def persist_eval_run(
    settings: Settings,
    *,
    dataset_name: str,
    aggregate_scores: dict[str, float],
) -> None:
    engine = init_db(settings)
    async with engine.begin() as conn:
        await conn.run_sync(Base.metadata.create_all)
    factory = get_session_factory()
    try:
        async with factory() as db:
            run = EvalRun(
                workspace_id=None,
                dataset_name=dataset_name,
                llm_model=settings.llm_model,
                embedding_model=settings.embedding_model,
                reranker_model=settings.reranker_model,
                config={
                    "faiss_top_k": settings.retrieval_faiss_top_k,
                    "bm25_top_k": settings.retrieval_bm25_top_k,
                    "rrf_k": settings.retrieval_rrf_k,
                    "reranker_top_k": settings.reranker_top_k,
                },
                aggregate_scores=aggregate_scores,
            )
            db.add(run)
            await db.commit()
    finally:
        await dispose_db()


def main() -> int:
    parser = argparse.ArgumentParser(description="Run RAGAS evaluation for DocMind AI.")
    parser.add_argument(
        "--dataset",
        type=Path,
        default=Path(__file__).resolve().parent / "datasets" / "golden_qa.jsonl",
    )
    parser.add_argument(
        "--docs-dir",
        type=Path,
        default=Path(__file__).resolve().parent / "datasets" / "sample_docs",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path(__file__).resolve().parent / "reports" / "latest.json",
    )
    parser.add_argument("--min-faithfulness", type=float, default=0.70)
    parser.add_argument("--min-context-precision", type=float, default=0.65)
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Validate dataset and RAGAS metric setup without calling Gemini APIs.",
    )
    args = parser.parse_args()

    settings = get_settings()
    golden = load_golden_dataset(args.dataset)
    print(f"Loaded {len(golden)} golden QA samples from {args.dataset}")

    if args.dry_run:
        api_key = (
            settings.google_api_key.get_secret_value()
            if settings.google_api_key
            else "dry-run-key"
        )
        metrics, _, _ = build_ragas_metrics(
            api_key=api_key,
            llm_model=settings.llm_model,
            embedding_model=settings.embedding_model,
        )
        print("Dry-run OK. Configured metrics:", [m.name for m in metrics])
        return 0

    if not settings.google_api_key:
        print("ERROR: GOOGLE_API_KEY is required for live RAGAS evaluation.", file=sys.stderr)
        return 1

    samples, details = asyncio.run(
        collect_rag_samples(settings, golden=golden, docs_dir=args.docs_dir)
    )
    dataset = EvaluationDataset(samples=samples)
    metrics, ragas_llm, ragas_emb = build_ragas_metrics(
        api_key=settings.google_api_key.get_secret_value(),
        llm_model=settings.llm_model,
        embedding_model=settings.embedding_model,
    )

    result = evaluate(
        dataset=dataset,
        metrics=metrics,
        llm=ragas_llm,
        embeddings=ragas_emb,
        show_progress=True,
    )

    df = result.to_pandas()
    metric_names = (
        "faithfulness",
        "answer_relevancy",
        "context_precision",
        "context_recall",
    )
    score_cols = [c for c in metric_names if c in df.columns]
    aggregate = {col: round(float(df[col].mean()), 4) for col in score_cols}

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps({"aggregate_scores": aggregate, "samples": details}, indent=2),
        encoding="utf-8",
    )
    asyncio.run(
        persist_eval_run(
            settings,
            dataset_name=args.dataset.name,
            aggregate_scores=aggregate,
        )
    )

    print("RAGAS Aggregate Scores:", json.dumps(aggregate, indent=2))
    if aggregate.get("faithfulness", 0.0) < args.min_faithfulness:
        print(f"FAIL: faithfulness below threshold {args.min_faithfulness}", file=sys.stderr)
        return 1
    if aggregate.get("context_precision", 0.0) < args.min_context_precision:
        print(
            f"FAIL: context_precision below threshold {args.min_context_precision}",
            file=sys.stderr,
        )
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
