"""Workspace query performance and token telemetry summary service."""

from __future__ import annotations

import math
import uuid

from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from app.core.auth import CurrentUser
from app.db.models import ChatMessage, MessageRole
from app.services.workspace_service import get_workspace_for_user


def _percentile(sorted_values: list[float], pct: float) -> float:
    if not sorted_values:
        return 0.0
    if len(sorted_values) == 1:
        return round(sorted_values[0], 2)
    idx = (len(sorted_values) - 1) * pct
    low = math.floor(idx)
    high = math.ceil(idx)
    if low == high:
        return round(sorted_values[low], 2)
    frac = idx - low
    val = sorted_values[low] * (1 - frac) + sorted_values[high] * frac
    return round(val, 2)


async def get_metrics_summary(
    db: AsyncSession,
    *,
    workspace_id: uuid.UUID,
    user: CurrentUser,
) -> dict:
    await get_workspace_for_user(db, workspace_id=workspace_id, user=user)

    stmt = select(ChatMessage.metrics).where(
        ChatMessage.workspace_id == workspace_id,
        ChatMessage.role == MessageRole.ASSISTANT.value,
    )
    rows = (await db.execute(stmt)).scalars().all()

    totals: list[float] = []
    reranks: list[float] = []
    ttfts: list[float] = []
    in_tokens = 0
    out_tokens = 0

    for m in rows:
        if not m:
            continue
        timings = m.get("timings_ms", {})
        tokens = m.get("tokens", {})
        if "total" in timings:
            totals.append(float(timings["total"]))
        if "rerank" in timings:
            reranks.append(float(timings["rerank"]))
        if "llm_ttft" in timings:
            ttfts.append(float(timings["llm_ttft"]))
        in_tokens += int(tokens.get("input_tokens", 0) or 0)
        out_tokens += int(tokens.get("output_tokens", 0) or 0)

    totals_sorted = sorted(totals)
    return {
        "workspace_id": workspace_id,
        "query_count": len(totals),
        "avg_total_ms": round(sum(totals) / len(totals), 2) if totals else 0.0,
        "p50_total_ms": _percentile(totals_sorted, 0.50),
        "p95_total_ms": _percentile(totals_sorted, 0.95),
        "avg_rerank_ms": round(sum(reranks) / len(reranks), 2) if reranks else 0.0,
        "avg_llm_ttft_ms": round(sum(ttfts) / len(ttfts), 2) if ttfts else 0.0,
        "total_input_tokens": in_tokens,
        "total_output_tokens": out_tokens,
    }
