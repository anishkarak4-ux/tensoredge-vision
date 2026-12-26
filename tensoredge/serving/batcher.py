"""
Asynchronous Dynamic Request Batcher for Production Serving.
Aggregates concurrent incoming requests into micro-batches up to max_batch_size
or max_latency_ms timeout to maximize GPU/CPU vectorization throughput.
"""

import asyncio
import time
from collections.abc import Callable
from typing import Any

import numpy as np


class BatchRequest:
    """Represents a single request in the dynamic batch queue."""

    def __init__(self, image: np.ndarray):
        self.image = image
        self.future: asyncio.Future = asyncio.get_event_loop().create_future()
        self.arrival_time: float = time.time()


class AsyncDynamicBatcher:
    """
    Producer-consumer dynamic batcher with latency-bound aggregation window.
    """

    def __init__(
        self,
        inference_fn: Callable[[np.ndarray], list[Any]],
        max_batch_size: int = 16,
        max_latency_ms: float = 10.0,
    ):
        self.inference_fn = inference_fn
        self.max_batch_size = max_batch_size
        self.max_latency_sec = max_latency_ms / 1000.0

        self.queue: asyncio.Queue[BatchRequest] = asyncio.Queue()
        self.worker_task: asyncio.Task | None = None
        self.is_running: bool = False

    def start(self):
        """Starts the background batching worker."""
        if not self.is_running:
            self.is_running = True
            self.worker_task = asyncio.create_task(self._batching_loop())

    async def stop(self):
        """Stops the background batching worker cleanly."""
        self.is_running = False
        if self.worker_task:
            self.worker_task.cancel()
            try:
                await self.worker_task
            except asyncio.CancelledError:
                pass

    async def submit(self, image: np.ndarray) -> Any:
        """Submits a single image and awaits its batch-processed result."""
        req = BatchRequest(image)
        await self.queue.put(req)
        return await req.future

    async def _batching_loop(self):
        """Continuous background aggregation and batch inference loop."""
        while self.is_running:
            try:
                # Wait for the first request in the batch
                first_req = await self.queue.get()
                batch: list[BatchRequest] = [first_req]
                deadline = time.time() + self.max_latency_sec

                # Collect subsequent requests within the deadline window
                while len(batch) < self.max_batch_size:
                    time_remaining = deadline - time.time()
                    if time_remaining <= 0:
                        break
                    try:
                        req = await asyncio.wait_for(self.queue.get(), timeout=time_remaining)
                        batch.append(req)
                    except asyncio.TimeoutError:
                        break

                # Stack batch images
                images = np.stack([r.image for r in batch], axis=0)

                # Execute vectorized batch inference in a threadpool to avoid blocking event loop
                loop = asyncio.get_event_loop()
                results = await loop.run_in_executor(None, self.inference_fn, images)

                # Dispatch individual results to callers
                for req, res in zip(batch, results):
                    if not req.future.done():
                        req.future.set_result(res)

            except asyncio.CancelledError:
                break
            except Exception as e:  # noqa: BLE001 - callers must always get a result or an error
                # In case of batch failure, fail all futures in current batch
                for req in batch:
                    if not req.future.done():
                        req.future.set_exception(e)
