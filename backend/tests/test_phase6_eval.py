"""Phase 6 verification tests: RAGAS dataset, metric setup, and EvalRun persistence."""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

from sqlalchemy import select

from app.core.config import Settings
from app.db.base import Base
from app.db.models import EvalRun
from app.db.session import dispose_db, get_session_factory, init_db

EVAL_SCRIPT = Path(__file__).resolve().parents[2] / "evals" / "run_ragas.py"
GOLDEN_PATH = Path(__file__).resolve().parents[2] / "evals" / "datasets" / "golden_qa.jsonl"


def _load_eval_module():
    spec = importlib.util.spec_from_file_location("run_ragas", EVAL_SCRIPT)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules["run_ragas"] = mod
    spec.loader.exec_module(mod)
    return mod


def test_golden_dataset_and_ragas_metric_construction() -> None:
    mod = _load_eval_module()
    samples = mod.load_golden_dataset(GOLDEN_PATH)
    assert len(samples) == 5
    assert all(s.question and s.ground_truth for s in samples)

    metrics, _, _ = mod.build_ragas_metrics(
        api_key="test-key",
        llm_model="gemini-3.5-flash-lite",
        embedding_model="models/gemini-embedding-001",
    )
    assert len(metrics) == 4


async def test_persist_eval_run(tmp_path: Path) -> None:
    mod = _load_eval_module()
    cfg = Settings(
        app_env="test",
        database_url=f"sqlite+aiosqlite:///{(tmp_path / 'eval.db').as_posix()}",
        data_dir=tmp_path / "data",
    )
    try:
        await mod.persist_eval_run(
            cfg,
            dataset_name="golden_qa.jsonl",
            aggregate_scores={"faithfulness": 0.92, "context_precision": 0.88},
        )
        engine = init_db(cfg)
        async with engine.begin() as conn:
            await conn.run_sync(Base.metadata.create_all)
        factory = get_session_factory()
        async with factory() as db:
            runs = (await db.execute(select(EvalRun))).scalars().all()
            assert len(runs) == 1
            assert runs[0].aggregate_scores["faithfulness"] == 0.92
    finally:
        await dispose_db()
