"""M7: asynchronous tracing. Gateway -> asyncio.Queue -> trace store.

`record()` never blocks or awaits: it enqueues with put_nowait and drops
(with a warning) only if the bounded queue is full, so user requests are
never delayed by trace persistence.
"""
import asyncio
import logging
from typing import Any, Optional

from app.config import settings
from app.models import Trace, UsageRecord
from app.database import SessionLocal

logger = logging.getLogger("tomato.tracing")


class TraceQueue:
    def __init__(self, maxsize: int = settings.tracing_queue_size):
        self.queue: asyncio.Queue = asyncio.Queue(maxsize=maxsize)
        self._worker: Optional[asyncio.Task] = None
        self.dropped = 0

    def record(self, **fields: Any) -> None:
        """Enqueue a trace dict. Non-blocking by design."""
        try:
            self.queue.put_nowait(fields)
        except asyncio.QueueFull:
            self.dropped += 1
            logger.warning("trace queue full, dropped trace #%s", self.dropped)

    def size(self) -> int:
        return self.queue.qsize()

    async def start(self) -> None:
        if self._worker is None or self._worker.done():
            self._worker = asyncio.create_task(self._run())
            logger.info("trace worker started")

    async def stop(self) -> None:
        if self._worker:
            # drain remaining traces before shutdown
            await self.queue.join()
            self._worker.cancel()
            try:
                await self._worker
            except asyncio.CancelledError:
                pass
            self._worker = None
            logger.info("trace worker stopped")

    async def wait_drained(self, timeout: float = 5.0) -> bool:
        """Wait until the queue is empty (used by tests and shutdown)."""
        try:
            await asyncio.wait_for(self.queue.join(), timeout=timeout)
            return True
        except asyncio.TimeoutError:
            return False

    async def _persist(self, fields: dict) -> None:
        fields = dict(fields)  # never mutate the queued item
        write_usage = fields.pop("usage_record", True)
        async with SessionLocal() as db:
            db.add(Trace(**fields))
            # usage record shares the request id for reconciliation
            if write_usage:
                db.add(UsageRecord(
                    request_id=fields.get("request_id", ""),
                    team_id=fields.get("team_id"),
                    provider=fields.get("provider", ""),
                    model=fields.get("model", ""),
                    input_tokens=fields.get("input_tokens", 0),
                    output_tokens=fields.get("output_tokens", 0),
                    cost_inr=fields.get("cost_inr", 0.0),
                ))
            await db.commit()

    async def _run(self) -> None:
        while True:
            fields = await self.queue.get()
            try:
                await self._persist(fields)
            except Exception:  # never crash the worker
                logger.exception("failed to persist trace")
            finally:
                self.queue.task_done()


trace_queue = TraceQueue()
