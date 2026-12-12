"""Structured logging configuration and stage timing tracker."""

from __future__ import annotations

import logging
import sys
import time
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import asdict, dataclass, field

import structlog


def configure_logging(*, level: str = "INFO", json_logs: bool = False) -> None:
    """Configure stdlib logging and structlog processors."""
    log_level = getattr(logging, level.upper(), logging.INFO)

    shared_processors: list[structlog.types.Processor] = [
        structlog.contextvars.merge_contextvars,
        structlog.stdlib.add_log_level,
        structlog.stdlib.add_logger_name,
        structlog.processors.TimeStamper(fmt="iso", utc=True),
        structlog.processors.StackInfoRenderer(),
        structlog.processors.format_exc_info,
    ]

    renderer: structlog.types.Processor = (
        structlog.processors.JSONRenderer()
        if json_logs
        else structlog.dev.ConsoleRenderer(colors=sys.stderr.isatty())
    )

    structlog.configure(
        processors=[
            *shared_processors,
            structlog.stdlib.ProcessorFormatter.wrap_for_formatter,
        ],
        logger_factory=structlog.stdlib.LoggerFactory(),
        wrapper_class=structlog.stdlib.BoundLogger,
        cache_logger_on_first_use=True,
    )

    formatter = structlog.stdlib.ProcessorFormatter(
        foreign_pre_chain=shared_processors,
        processors=[
            structlog.stdlib.ProcessorFormatter.remove_processors_meta,
            renderer,
        ],
    )

    handler = logging.StreamHandler(sys.stdout)
    handler.setFormatter(formatter)

    root_logger = logging.getLogger()
    root_logger.handlers.clear()
    root_logger.addHandler(handler)
    root_logger.setLevel(log_level)

    # Quiet noisy third-party loggers unless warning+
    for noisy in ("uvicorn.access", "httpx", "httpcore"):
        logging.getLogger(noisy).setLevel(max(log_level, logging.WARNING))


def get_logger(name: str) -> structlog.stdlib.BoundLogger:
    """Return a structured logger bound to module name."""
    return structlog.get_logger(name)


@dataclass
class StageTimings:
    """Collects millisecond timings per RAG pipeline stage."""

    stages_ms: dict[str, float] = field(default_factory=dict)
    _start: float = field(default_factory=time.perf_counter, repr=False)

    @contextmanager
    def track(self, stage: str) -> Iterator[None]:
        """Measure elapsed wall-clock milliseconds for a named stage."""
        t0 = time.perf_counter()
        try:
            yield
        finally:
            self.stages_ms[stage] = round((time.perf_counter() - t0) * 1000.0, 2)

    def record(self, stage: str, elapsed_ms: float) -> None:
        """Record an externally measured stage duration in milliseconds."""
        self.stages_ms[stage] = round(elapsed_ms, 2)

    def total_ms(self) -> float:
        """Return total elapsed milliseconds since StageTimings creation."""
        return round((time.perf_counter() - self._start) * 1000.0, 2)

    def to_dict(self) -> dict[str, float]:
        """Serialize stage timings plus total_ms."""
        data = dict(self.stages_ms)
        data["total"] = self.total_ms()
        return data


@dataclass
class TokenUsage:
    """Normalized token usage metrics across providers."""

    input_tokens: int = 0
    output_tokens: int = 0

    @property
    def total_tokens(self) -> int:
        return self.input_tokens + self.output_tokens

    def to_dict(self) -> dict[str, int]:
        return asdict(self)
